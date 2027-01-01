//! Interpret a selected Zarr sample as pixels for the shared image pipeline.
use crate::image_processing::{
    center_crop_resize_options, image_to_payload_with_alpha, ARAwareTransform, ImageEncoding,
    PyramidalRescaleConfig,
};
use crate::structs::ImagePayload;
use fast_image_resize as fr;
use image::{ColorType, DynamicImage, ImageDecoder, ImageError, ImageResult};
use serde::Deserialize;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum ImageLayout {
    Chw,
    Hwc,
}

#[derive(Clone, Copy)]
pub(super) struct ImageSpec {
    width: u32,
    height: u32,
    color: ColorType,
    layout: ImageLayout,
}

impl ImageSpec {
    pub(super) fn new(
        layout: ImageLayout,
        shape: &[u64],
        dtype: &str,
        encoding: ImageEncoding,
    ) -> Result<Self, String> {
        let (&height, &width, channels) = match (shape, layout) {
            ([h, w], _) => (h, w, 1),
            ([c, h, w], ImageLayout::Chw) | ([h, w, c], ImageLayout::Hwc) => (h, w, *c),
            _ => return Err(format!("Zarr image needs a 2D or 3D sample, got {shape:?}")),
        };
        let dimension = |n| {
            u32::try_from(n)
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("invalid Zarr image dimensions {width} x {height}"))
        };
        let color = match (dtype, channels) {
            ("uint8", 1) => ColorType::L8,
            ("uint8", 2) => ColorType::La8,
            ("uint8", 3) => ColorType::Rgb8,
            ("uint8", 4) => ColorType::Rgba8,
            ("uint16", 1) => ColorType::L16,
            ("uint16", 2) => ColorType::La16,
            ("uint16", 3) => ColorType::Rgb16,
            ("uint16", 4) => ColorType::Rgba16,
            ("float32", 3) => ColorType::Rgb32F,
            ("float32", 4) => ColorType::Rgba32F,
            _ => {
                return Err(format!(
                    "unsupported Zarr image with dtype {dtype} and {channels} channels"
                ))
            }
        };
        let spec = Self {
            width: dimension(width)?,
            height: dimension(height)?,
            color,
            layout,
        };
        encoding.check_color(spec.color)?;
        Ok(spec)
    }

    pub(super) fn check_tile_size(self, size: u32) -> Result<(), String> {
        if size == 0 || self.width.min(self.height) < size {
            return Err(format!(
                "Zarr frame {}x{} cannot fit pyramidal img_size {size}",
                self.width, self.height
            ));
        }
        Ok(())
    }

    /// Produce tiles in frame order on the blocking pool. The sink blocks
    /// when its bounded queue is full and returns false when the reader stops.
    pub(super) fn build_pyramid(
        self,
        bytes: &[u8],
        pyramid: PyramidalRescaleConfig,
        encoding: ImageEncoding,
        limit: usize,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(String, ImagePayload) -> bool,
    ) -> ImageResult<()> {
        if limit == 0 || cancelled() {
            return Ok(());
        }
        let img_size = pyramid.img_size;
        self.check_tile_size(img_size)
            .map_err(std::io::Error::other)?;
        let pixel_bytes = usize::from(self.color.bytes_per_pixel());
        let expected_len = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(pixel_bytes))
            .ok_or_else(|| {
                ImageError::IoError(std::io::Error::other("Zarr image size overflow"))
            })?;
        if bytes.len() != expected_len {
            return Err(ImageError::IoError(std::io::Error::other(
                "invalid Zarr image byte length",
            )));
        }

        if matches!(self.color, ColorType::Rgb32F | ColorType::Rgba32F)
            && bytes
                .as_chunks::<4>()
                .0
                .iter()
                .any(|&v| !(0.0..=1.0).contains(&f32::from_ne_bytes(v)))
        {
            return Err(std::io::Error::other(
                "float32 pyramid pixels must be finite and in [0, 1]",
            )
            .into());
        }
        let (pixel_type, plane_pixel_type) = self.fast_resize_types().ok_or_else(|| {
            ImageError::IoError(std::io::Error::other(format!(
                "pyramidal_rescale requires uint8, uint16, or float32 pixels, got {:?}",
                self.color
            )))
        })?;
        let channels = usize::from(self.color.channel_count());
        let mut resizer = fr::Resizer::new();
        let mut dst_plane = (channels > 1 && matches!(self.layout, ImageLayout::Chw))
            .then(|| fr::images::Image::new(img_size, img_size, plane_pixel_type));

        let mut remaining = limit;
        let mut send = |suffix, mut data: Vec<u8>, resized| -> ImageResult<bool> {
            // Lanczos has negative lobes. Keep normalized floats in range,
            // including before RGB8 conversion or alpha compositing.
            if resized && plane_pixel_type == fr::PixelType::F32 {
                for value in data.as_chunks_mut::<4>().0 {
                    *value = f32::from_ne_bytes(*value).clamp(0.0, 1.0).to_ne_bytes();
                }
            }
            let payload = self.finish_resize(data, img_size, img_size, encoding)?;
            remaining -= 1;
            Ok(emit(suffix, payload) && remaining != 0)
        };

        let side = self.width.min(self.height);
        let overview = (self.width > img_size || self.height > img_size).then_some((
            (self.width - side) / 2,
            (self.height - side) / 2,
            side,
        ));
        if overview.is_some() {
            let data = self.resize_raw(
                bytes,
                (pixel_type, plane_pixel_type),
                (img_size, img_size),
                overview,
                &mut resizer,
                dst_plane.as_mut(),
            )?;
            if !send("full".into(), data, true)? {
                return Ok(());
            }
        }

        // Collect power-of-two tile sizes from img_size up to min(width, height).
        let mut scales = Vec::new();
        let mut tile_size = img_size;
        while tile_size <= side {
            let ny = self.height / tile_size;
            let nx = self.width / tile_size;
            if tile_size == img_size || ny > 1 || nx > 1 {
                scales.push((tile_size, ny, nx));
            }
            match tile_size.checked_mul(2) {
                Some(next) => tile_size = next,
                None => break,
            }
        }
        // Serve coarse intermediate scales before finest native tiles.
        scales.reverse();

        for (tile_size, ny, nx) in scales {
            let top0 = (self.height - ny * tile_size) / 2;
            let left0 = (self.width - nx * tile_size) / 2;
            for iy in 0..ny {
                for ix in 0..nx {
                    if cancelled() {
                        return Ok(());
                    }
                    let top = top0 + iy * tile_size;
                    let left = left0 + ix * tile_size;
                    // A rectangular frame can have a grid square identical
                    // to the unfiltered overview. Emit that region only once.
                    if overview == Some((left, top, tile_size)) {
                        continue;
                    }
                    if pyramid.multicrop_min_tile_std > 0.0
                        && !self.tile_passes(
                            bytes,
                            top,
                            left,
                            tile_size,
                            pyramid.multicrop_min_tile_std,
                        )
                    {
                        continue;
                    }
                    let data = if tile_size == img_size {
                        self.extract_tile_hwc(bytes, top, left, img_size)
                    } else {
                        self.resize_raw(
                            bytes,
                            (pixel_type, plane_pixel_type),
                            (img_size, img_size),
                            Some((left, top, tile_size)),
                            &mut resizer,
                            dst_plane.as_mut(),
                        )?
                    };
                    if !send(
                        format!("s{tile_size}_r{iy}_c{ix}"),
                        data,
                        tile_size != img_size,
                    )? {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    fn fast_resize_types(self) -> Option<(fr::PixelType, fr::PixelType)> {
        match self.color {
            ColorType::L8 => Some((fr::PixelType::U8, fr::PixelType::U8)),
            ColorType::La8 => Some((fr::PixelType::U8x2, fr::PixelType::U8)),
            ColorType::Rgb8 => Some((fr::PixelType::U8x3, fr::PixelType::U8)),
            ColorType::Rgba8 => Some((fr::PixelType::U8x4, fr::PixelType::U8)),
            ColorType::L16 => Some((fr::PixelType::U16, fr::PixelType::U16)),
            ColorType::La16 => Some((fr::PixelType::U16x2, fr::PixelType::U16)),
            ColorType::Rgb16 => Some((fr::PixelType::U16x3, fr::PixelType::U16)),
            ColorType::Rgba16 => Some((fr::PixelType::U16x4, fr::PixelType::U16)),
            ColorType::Rgb32F => Some((fr::PixelType::F32x3, fr::PixelType::F32)),
            ColorType::Rgba32F => Some((fr::PixelType::F32x4, fr::PixelType::F32)),
            _ => None,
        }
    }

    fn resize_raw(
        self,
        bytes: &[u8],
        (pixel_type, plane_pixel_type): (fr::PixelType, fr::PixelType),
        (dst_w, dst_h): (u32, u32),
        tile: Option<(u32, u32, u32)>,
        resizer: &mut fr::Resizer,
        dst_plane: Option<&mut fr::images::Image<'static>>,
    ) -> ImageResult<Vec<u8>> {
        let channels = usize::from(self.color.channel_count());
        let pixel_bytes = usize::from(self.color.bytes_per_pixel());
        let options = center_crop_resize_options().use_alpha(false);
        let mut resize =
            |src: &fr::images::ImageRef, dst: &mut fr::images::Image| -> ImageResult<()> {
                // ResizeOptions::crop still lets Lanczos sample outside the box.
                // A cropped view bounds the filter without copying the input.
                if let Some((left, top, side)) = tile {
                    let view = fr::images::CroppedImage::new(src, left, top, side, side)
                        .map_err(std::io::Error::other)?;
                    resizer.resize(&view, dst, &options)
                } else {
                    resizer.resize(src, dst, &options)
                }
                .map_err(std::io::Error::other)?;
                Ok(())
            };
        if channels == 1 || matches!(self.layout, ImageLayout::Hwc) {
            let src = fr::images::ImageRef::new(self.width, self.height, bytes, pixel_type)
                .map_err(std::io::Error::other)?;
            let mut dst = fr::images::Image::new(dst_w, dst_h, pixel_type);
            resize(&src, &mut dst)?;
            Ok(dst.into_vec())
        } else {
            let channel_bytes = pixel_bytes / channels;
            let plane_len = bytes.len() / channels;
            let dst_plane = dst_plane.expect("planar resize requires scratch dst_plane");
            let mut out = vec![0u8; dst_w as usize * dst_h as usize * pixel_bytes];
            for (c, plane) in bytes.chunks_exact(plane_len).enumerate() {
                let src =
                    fr::images::ImageRef::new(self.width, self.height, plane, plane_pixel_type)
                        .map_err(std::io::Error::other)?;
                resize(&src, dst_plane)?;
                interleave_plane(dst_plane.buffer(), &mut out, c, pixel_bytes, channel_bytes);
            }
            Ok(out)
        }
    }

    fn extract_tile_hwc(self, bytes: &[u8], top: u32, left: u32, tile_size: u32) -> Vec<u8> {
        let channels = usize::from(self.color.channel_count());
        let pixel_bytes = usize::from(self.color.bytes_per_pixel());
        let w = self.width as usize;
        let s = tile_size as usize;
        let top = top as usize;
        let left = left as usize;
        let mut out = vec![0u8; s * s * pixel_bytes];

        if channels == 1 || matches!(self.layout, ImageLayout::Hwc) {
            let row_bytes = s * pixel_bytes;
            for y in 0..s {
                let src_start = ((top + y) * w + left) * pixel_bytes;
                let dst_start = y * row_bytes;
                out[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&bytes[src_start..src_start + row_bytes]);
            }
        } else {
            let channel_bytes = pixel_bytes / channels;
            let plane_len = bytes.len() / channels;
            for (c, plane) in bytes.chunks_exact(plane_len).enumerate() {
                for y in 0..s {
                    let src_row_start = ((top + y) * w + left) * channel_bytes;
                    let src_row = &plane[src_row_start..src_row_start + s * channel_bytes];
                    let dst_row_start = y * s * pixel_bytes;
                    let dst_row = &mut out[dst_row_start..dst_row_start + s * pixel_bytes];
                    interleave_plane(src_row, dst_row, c, pixel_bytes, channel_bytes);
                }
            }
        }
        out
    }

    fn normalized_std(sum: f64, sum_sq: f64, count: f64, scale: f64) -> f64 {
        (sum_sq / count - (sum / count).powi(2)).max(0.0).sqrt() / scale
    }

    fn tile_passes(self, bytes: &[u8], top: u32, left: u32, size: u32, threshold: f64) -> bool {
        // Up to 2^21 pixels, even the sum of uint16 squares fits exactly in
        // f64 (53 bits), so integer accumulation preserves threshold decisions.
        if !matches!(self.layout, ImageLayout::Chw)
            || !matches!(
                self.color,
                ColorType::L16 | ColorType::La16 | ColorType::Rgb16 | ColorType::Rgba16
            )
            || u64::from(size).pow(2) > 1 << 21
        {
            return self.tile_max_channel_std(bytes, top, left, size) >= threshold;
        }
        let width = self.width as usize;
        let size = size as usize;
        let n = (size * size) as f64;
        let (words, _) = bytes.as_chunks::<2>();
        words
            .chunks_exact(width * self.height as usize)
            .any(|plane| {
                let mut sum = 0u64;
                let mut sum_sq = 0u64;
                for y in top as usize..top as usize + size {
                    let start = y * width + left as usize;
                    for &word in &plane[start..start + size] {
                        let x = u32::from(u16::from_ne_bytes(word));
                        sum += u64::from(x);
                        sum_sq += u64::from(x * x);
                    }
                }
                Self::normalized_std(sum as f64, sum_sq as f64, n, 65535.0) >= threshold
            })
    }

    /// Max per-channel population std in [0, 1] full-scale units over a tile.
    fn tile_max_channel_std(self, bytes: &[u8], top: u32, left: u32, tile_size: u32) -> f64 {
        let channels = usize::from(self.color.channel_count());
        let pixel_bytes = usize::from(self.color.bytes_per_pixel());
        let channel_bytes = pixel_bytes / channels;
        let scale = match channel_bytes {
            1 => 255.0_f64,
            2 => 65535.0_f64,
            _ => 1.0_f64,
        };
        let w = self.width as usize;
        let s = tile_size as usize;
        let top = top as usize;
        let left = left as usize;
        let count = (s * s) as f64;
        let read_val = |slice: &[u8], idx: usize| -> f64 {
            match channel_bytes {
                1 => f64::from(slice[idx]),
                2 => f64::from(u16::from_ne_bytes([slice[idx], slice[idx + 1]])),
                _ => f64::from(f32::from_ne_bytes([
                    slice[idx],
                    slice[idx + 1],
                    slice[idx + 2],
                    slice[idx + 3],
                ])),
            }
        };

        // A fixed stride can completely miss periodic details such as a checkerboard.
        let planar = matches!(self.layout, ImageLayout::Chw);
        let stride = if planar { channel_bytes } else { pixel_bytes };
        let channel_stride = if planar {
            bytes.len() / channels
        } else {
            channel_bytes
        };
        (0..channels)
            .map(|c| {
                // Variance is translation invariant. Centering at the first
                // pixel keeps flat float tiles exactly flat even for tiny gates.
                let offset = c * channel_stride;
                let origin = if channel_bytes == 4 || count > (1 << 21) as f64 {
                    read_val(bytes, offset + (top * w + left) * stride)
                } else {
                    0.0
                };
                let mut sum = 0.0;
                let mut sum_sq = 0.0;
                for y in top..top + s {
                    let row = y * w;
                    for x in left..left + s {
                        let v = read_val(bytes, offset + (row + x) * stride) - origin;
                        sum += v;
                        sum_sq += v * v;
                    }
                }
                Self::normalized_std(sum, sum_sq, count, scale)
            })
            .fold(0.0, f64::max)
    }

    pub(super) fn to_payload(
        self,
        bytes: Vec<u8>,
        transform: &Option<ARAwareTransform>,
        encoding: ImageEncoding,
    ) -> ImageResult<ImagePayload> {
        if let Some(result) = self.try_resize(&bytes, transform.as_ref(), encoding) {
            return result;
        }
        let image = self.decode(&bytes)?;
        // Zarr channels are independent planes, not alpha-premultiplied RGBA.
        image_to_payload_with_alpha(image, transform, &String::new(), encoding, false)
    }

    // Resize directly from U8/U16 pixels, before any full-resolution CHW transpose.
    fn try_resize(
        self,
        bytes: &[u8],
        transform: Option<&ARAwareTransform>,
        encoding: ImageEncoding,
    ) -> Option<ImageResult<ImagePayload>> {
        let (pixel_type, plane_pixel_type) = self.fast_resize_types()?;
        if plane_pixel_type == fr::PixelType::F32 {
            return None;
        }
        let transform = transform?;
        let pixel_bytes = usize::from(self.color.bytes_per_pixel());
        let expected_len = (self.width as usize)
            .checked_mul(self.height as usize)?
            .checked_mul(pixel_bytes)?;
        if bytes.len() != expected_len {
            return Some(Err(ImageError::IoError(std::io::Error::other(
                "invalid Zarr image byte length",
            ))));
        }

        let (dst_w, dst_h) = transform.target_size(self.width, self.height, None);
        if dst_w == self.width && dst_h == self.height {
            return None;
        }

        // Conversion and encoding need a DynamicImage. Only take that extra
        // copy when we can avoid transposing a larger planar input.
        if (encoding.encode_images || encoding.img_to_rgb8)
            && (self.layout != ImageLayout::Chw
                || self.color.channel_count() == 1
                || u64::from(dst_w) * u64::from(dst_h)
                    >= u64::from(self.width) * u64::from(self.height))
        {
            return None;
        }
        let channels = usize::from(self.color.channel_count());
        // Zarr channels are independent planes, not alpha-premultiplied RGBA.
        let mut resizer = fr::Resizer::new();

        let mut dst_plane = (channels > 1 && matches!(self.layout, ImageLayout::Chw))
            .then(|| fr::images::Image::new(dst_w, dst_h, plane_pixel_type));
        let data = match self.resize_raw(
            bytes,
            (pixel_type, plane_pixel_type),
            (dst_w, dst_h),
            None,
            &mut resizer,
            dst_plane.as_mut(),
        ) {
            Ok(data) => data,
            Err(e) => return Some(Err(e)),
        };

        Some(self.finish_resize(data, dst_w, dst_h, encoding))
    }

    fn finish_resize(
        self,
        data: Vec<u8>,
        width: u32,
        height: u32,
        encoding: ImageEncoding,
    ) -> ImageResult<ImagePayload> {
        if encoding.encode_images || encoding.img_to_rgb8 {
            let resized = Self {
                width,
                height,
                layout: ImageLayout::Hwc,
                ..self
            };
            return crate::image_processing::finish_image_payload(
                resized.decode(&data)?,
                encoding,
                self.width as usize,
                self.height as usize,
            );
        }
        let channels = usize::from(self.color.channel_count());
        Ok(ImagePayload {
            data: Arc::new(data),
            original_height: self.height as usize,
            original_width: self.width as usize,
            height: height as usize,
            width: width as usize,
            channels: channels as i8,
            bit_depth: usize::from(self.color.bits_per_pixel()) / channels,
            is_encoded: false,
        })
    }

    pub(super) fn decode(self, bytes: &[u8]) -> ImageResult<DynamicImage> {
        DynamicImage::from_decoder(ZarrPixels { spec: self, bytes })
    }
}

fn interleave_plane(
    plane: &[u8],
    dst: &mut [u8],
    channel: usize,
    pixel_bytes: usize,
    channel_bytes: usize,
) {
    let offset = channel * channel_bytes;
    for (value, pixel) in plane
        .chunks_exact(channel_bytes)
        .zip(dst.chunks_exact_mut(pixel_bytes))
    {
        pixel[offset..offset + channel_bytes].copy_from_slice(value);
    }
}

// DynamicImage allocates the correctly typed pixel buffer. Zarr supplies decoded
// samples in native byte order, so only planar channels need rearranging.
struct ZarrPixels<'a> {
    spec: ImageSpec,
    bytes: &'a [u8],
}

impl ImageDecoder for ZarrPixels<'_> {
    fn dimensions(&self) -> (u32, u32) {
        (self.spec.width, self.spec.height)
    }

    fn color_type(&self) -> ColorType {
        self.spec.color
    }

    fn read_image(self, dst: &mut [u8]) -> ImageResult<()> {
        if self.bytes.len() != dst.len() {
            return Err(ImageError::IoError(std::io::Error::other(
                "invalid Zarr image byte length",
            )));
        }
        let channels = usize::from(self.spec.color.channel_count());
        if channels == 1 || matches!(self.spec.layout, ImageLayout::Hwc) {
            dst.copy_from_slice(self.bytes);
        } else {
            let pixel_bytes = usize::from(self.spec.color.bytes_per_pixel());
            let channel_bytes = pixel_bytes / channels;
            for (c, plane) in self.bytes.chunks_exact(dst.len() / channels).enumerate() {
                interleave_plane(plane, dst, c, pixel_bytes, channel_bytes);
            }
        }
        Ok(())
    }

    fn read_image_boxed(self: Box<Self>, dst: &mut [u8]) -> ImageResult<()> {
        self.read_image(dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_processing::{EncodeFormat, ImageTransformConfig};
    use image::GenericImageView;

    fn square_transform(size: u32) -> Option<ARAwareTransform> {
        Some(
            ImageTransformConfig {
                crop_and_resize: true,
                default_image_size: size,
                downsampling_ratio: 1,
                min_aspect_ratio: 1.0,
                max_aspect_ratio: 1.0,
                pre_encode_images: false,
                image_to_rgb8: false,
                encode_format: EncodeFormat::default(),
                jpeg_quality: 92,
                pyramidal_rescale: None,
            }
            .get_ar_aware_transform(),
        )
    }

    #[test]
    fn planar_chw_u16_fast_path_matches_dynamic_image_resize() {
        let (c, h, w) = (3usize, 48usize, 64usize);
        let mut bytes = Vec::with_capacity(c * h * w * 2);
        for ch in 0..c {
            for y in 0..h {
                for x in 0..w {
                    let val = ((ch * 10000) + (y * 137) + (x * 53)) as u16;
                    bytes.extend_from_slice(&val.to_ne_bytes());
                }
            }
        }
        let enc = ImageEncoding::default();
        let spec = ImageSpec::new(
            ImageLayout::Chw,
            &[c as u64, h as u64, w as u64],
            "uint16",
            enc,
        )
        .unwrap();
        let tfm = square_transform(24);

        for img_to_rgb8 in [false, true] {
            let enc = ImageEncoding { img_to_rgb8, ..enc };
            let fast = spec.try_resize(&bytes, tfm.as_ref(), enc).unwrap().unwrap();
            let reference = image_to_payload_with_alpha(
                spec.decode(&bytes).unwrap(),
                &tfm,
                &String::new(),
                enc,
                false,
            )
            .unwrap();

            assert_eq!(fast.width, reference.width);
            assert_eq!(fast.height, reference.height);
            assert_eq!(fast.original_width, reference.original_width);
            assert_eq!(fast.original_height, reference.original_height);
            assert_eq!(fast.channels, reference.channels);
            assert_eq!(fast.bit_depth, reference.bit_depth);
            assert_eq!(fast.data.as_slice(), reference.data.as_slice());
        }
    }

    #[test]
    fn planar_chw_and_hwc_4ch_u16_resize_independently_of_channel_3() {
        let (c, h, w) = (4usize, 48usize, 64usize);
        let mut chw = Vec::with_capacity(c * h * w * 2);
        let mut hwc = vec![0u8; c * h * w * 2];
        for ch in 0..c {
            for y in 0..h {
                for x in 0..w {
                    // Zero channel 3 to verify channels 0..3 are not alpha-premultiplied.
                    let val = if ch == 3 {
                        0u16
                    } else {
                        ((ch + 1) * 8000 + y * 97 + x * 41) as u16
                    };
                    let ne = val.to_ne_bytes();
                    chw.extend_from_slice(&ne);
                    let dst = ((y * w + x) * c + ch) * 2;
                    hwc[dst..dst + 2].copy_from_slice(&ne);
                }
            }
        }
        let tfm = square_transform(24);
        let enc = ImageEncoding::default();
        let chw_spec = ImageSpec::new(
            ImageLayout::Chw,
            &[c as u64, h as u64, w as u64],
            "uint16",
            enc,
        )
        .unwrap();
        let hwc_spec = ImageSpec::new(
            ImageLayout::Hwc,
            &[h as u64, w as u64, c as u64],
            "uint16",
            enc,
        )
        .unwrap();

        let from_chw = chw_spec.to_payload(chw.clone(), &tfm, enc).unwrap();
        let from_hwc = hwc_spec.to_payload(hwc, &tfm, enc).unwrap();

        assert_eq!(from_chw.data.as_slice(), from_hwc.data.as_slice());
        let ch0_max = from_chw
            .data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|px| u16::from_ne_bytes([px[0], px[1]]))
            .max()
            .unwrap();
        assert!(ch0_max > 0);

        // Encoding (PNG) must match the unencoded path and not premultiply channels 0..3 by channel 3.
        let png_enc = ImageEncoding {
            encode_images: true,
            img_to_rgb8: false,
            encode_format: EncodeFormat::Png,
            jpeg_quality: 92,
        };
        let encoded = chw_spec.to_payload(chw, &tfm, png_enc).unwrap();
        assert!(encoded.is_encoded);
        let decoded_png = image::load_from_memory(&encoded.data).unwrap();
        assert_eq!(decoded_png.as_bytes(), from_chw.data.as_slice());
    }

    #[test]
    fn spec_validates_shapes_dtypes_and_encoding() {
        let raw = ImageEncoding::default();
        assert!(ImageSpec::new(ImageLayout::Chw, &[4, 5], "uint8", raw).is_ok());
        assert!(ImageSpec::new(ImageLayout::Chw, &[3, 4, 5], "uint8", raw).is_ok());
        assert!(ImageSpec::new(ImageLayout::Hwc, &[4, 5, 4], "uint16", raw).is_ok());
        assert!(ImageSpec::new(ImageLayout::Chw, &[3, 4, 5], "float32", raw).is_ok());

        // Invalid rank, zero dim, unsupported channel count / dtype.
        assert!(ImageSpec::new(ImageLayout::Chw, &[4], "uint8", raw).is_err());
        assert!(ImageSpec::new(ImageLayout::Chw, &[1, 3, 4, 5], "uint8", raw).is_err());
        assert!(ImageSpec::new(ImageLayout::Chw, &[0, 5], "uint8", raw).is_err());
        assert!(ImageSpec::new(ImageLayout::Chw, &[5, 4, 5], "uint8", raw).is_err());
        assert!(ImageSpec::new(ImageLayout::Chw, &[3, 4, 5], "int32", raw).is_err());
        assert!(ImageSpec::new(ImageLayout::Chw, &[1, 4, 5], "float32", raw).is_err());

        // Encoding compatibility checks.
        let jpeg_raw = ImageEncoding {
            encode_images: true,
            img_to_rgb8: false,
            encode_format: EncodeFormat::Jpeg,
            jpeg_quality: 85,
        };
        assert!(ImageSpec::new(ImageLayout::Chw, &[3, 4, 5], "uint8", jpeg_raw).is_ok());
        assert!(ImageSpec::new(ImageLayout::Chw, &[4, 4, 5], "uint8", jpeg_raw).is_err());
        assert!(ImageSpec::new(ImageLayout::Chw, &[3, 4, 5], "uint16", jpeg_raw).is_err());
        assert!(ImageSpec::new(ImageLayout::Chw, &[3, 4, 5], "float32", jpeg_raw).is_err());

        let png_raw = ImageEncoding {
            encode_images: true,
            img_to_rgb8: false,
            encode_format: EncodeFormat::Png,
            jpeg_quality: 85,
        };
        assert!(ImageSpec::new(ImageLayout::Chw, &[4, 4, 5], "uint16", png_raw).is_ok());
        assert!(ImageSpec::new(ImageLayout::Chw, &[3, 4, 5], "float32", png_raw).is_err());

        let jpeg_rgb8 = ImageEncoding {
            img_to_rgb8: true,
            ..jpeg_raw
        };
        assert!(ImageSpec::new(ImageLayout::Chw, &[4, 4, 5], "float32", jpeg_rgb8).is_ok());
    }

    #[test]
    fn decode_chw_and_hwc_uint8_uint16_float32() {
        let raw = ImageEncoding::default();

        // 2x3 RGB uint8: CHW planar -> interleaved HWC matches direct HWC.
        let hwc_u8: Vec<u8> = (0u8..18).collect();
        let mut chw_u8 = Vec::with_capacity(18);
        for c in 0..3 {
            for p in 0..6 {
                chw_u8.push(hwc_u8[p * 3 + c]);
            }
        }
        let img_chw = ImageSpec::new(ImageLayout::Chw, &[3, 2, 3], "uint8", raw)
            .unwrap()
            .decode(&chw_u8)
            .unwrap();
        let img_hwc = ImageSpec::new(ImageLayout::Hwc, &[2, 3, 3], "uint8", raw)
            .unwrap()
            .decode(&hwc_u8)
            .unwrap();
        assert_eq!(img_chw.dimensions(), (3, 2));
        assert_eq!(img_chw.as_bytes(), hwc_u8.as_slice());
        assert_eq!(img_hwc.as_bytes(), hwc_u8.as_slice());

        // 2x2 LA uint16 CHW.
        let hwc_u16: Vec<u16> = vec![10, 20, 30, 40, 50, 60, 70, 80];
        let mut chw_u16_bytes = Vec::new();
        for c in 0..2 {
            for p in 0..4 {
                chw_u16_bytes.extend_from_slice(&hwc_u16[p * 2 + c].to_ne_bytes());
            }
        }
        let img_u16 = ImageSpec::new(ImageLayout::Chw, &[2, 2, 2], "uint16", raw)
            .unwrap()
            .decode(&chw_u16_bytes)
            .unwrap();
        let expected_u16_bytes: Vec<u8> = hwc_u16.iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert_eq!(img_u16.as_bytes(), expected_u16_bytes.as_slice());

        // 1x2 RGB float32 CHW.
        let hwc_f32: Vec<f32> = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let mut chw_f32_bytes = Vec::new();
        for c in 0..3 {
            for p in 0..2 {
                chw_f32_bytes.extend_from_slice(&hwc_f32[p * 3 + c].to_ne_bytes());
            }
        }
        let img_f32 = ImageSpec::new(ImageLayout::Chw, &[3, 1, 2], "float32", raw)
            .unwrap()
            .decode(&chw_f32_bytes)
            .unwrap();
        let expected_f32_bytes: Vec<u8> = hwc_f32.iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert_eq!(img_f32.as_bytes(), expected_f32_bytes.as_slice());

        // Wrong byte length fails cleanly.
        let spec = ImageSpec::new(ImageLayout::Chw, &[2, 3], "uint8", raw).unwrap();
        assert!(spec.decode(&[0u8; 5]).is_err());
    }

    impl ImageSpec {
        fn collect_tiles(
            self,
            bytes: Vec<u8>,
            pyramid: PyramidalRescaleConfig,
            encoding: ImageEncoding,
            base_id: &str,
            limit: usize,
        ) -> ImageResult<Vec<(String, ImagePayload)>> {
            let mut tiles = Vec::new();
            self.build_pyramid(
                &bytes,
                pyramid,
                encoding,
                limit,
                || false,
                |suffix, payload| {
                    tiles.push((format!("{base_id}#{suffix}"), payload));
                    true
                },
            )?;
            Ok(tiles)
        }
    }

    #[test]
    fn pyramidal_rescale_emits_full_plus_intermediate_plus_native_tiles() {
        // 4x64x64 with img_size=16 mirrors 4x2048x2048 with img_size=512:
        // 1 full (64->16) + 4 mid (32->16) + 16 native (16x16) = 21 samples.
        let (c, h, w) = (4usize, 64usize, 64usize);
        let mut bytes = Vec::with_capacity(c * h * w * 2);
        for ch in 0..c {
            for y in 0..h {
                for x in 0..w {
                    let val = ((ch * 10000) + ((y / 16) * 4 + (x / 16)) * 500 + (y % 16)) as u16;
                    bytes.extend_from_slice(&val.to_ne_bytes());
                }
            }
        }
        let spec = ImageSpec::new(
            ImageLayout::Chw,
            &[c as u64, h as u64, w as u64],
            "uint16",
            ImageEncoding::default(),
        )
        .unwrap();
        let pyramid = PyramidalRescaleConfig {
            img_size: 16,
            multicrop_min_tile_std: -1.0,
        };
        let limited = spec
            .collect_tiles(bytes.clone(), pyramid, ImageEncoding::default(), "fov0", 2)
            .unwrap();
        assert_eq!(limited.len(), 2);
        assert_eq!(limited[1].0, "fov0#s32_r0_c0");
        let out = spec
            .collect_tiles(bytes, pyramid, ImageEncoding::default(), "fov0", usize::MAX)
            .unwrap();
        assert_eq!(out.len(), 21);
        assert_eq!(out[0].0, "fov0#full");
        assert!(out[1..5].iter().all(|(id, _)| id.starts_with("fov0#s32_")));
        assert!(out[5..21].iter().all(|(id, _)| id.starts_with("fov0#s16_")));
        for (_, payload) in &out {
            assert_eq!((payload.width, payload.height), (16, 16));
            assert_eq!((payload.original_width, payload.original_height), (64, 64));
            assert_eq!(payload.channels, 4);
            assert_eq!(payload.bit_depth, 16);
        }
        // Native tile (r=2, c=3) should carry exact unresized pixels.
        let (_, tile) = out.iter().find(|(id, _)| id == "fov0#s16_r2_c3").unwrap();
        let first_px_ch0 = u16::from_ne_bytes([tile.data[0], tile.data[1]]);
        assert_eq!(first_px_ch0, (2 * 4 + 3) * 500);
    }

    #[test]
    fn planar_u16_gate_matches_full_scan_at_threshold() {
        // Only the last channel varies. Use an off-center crop with a bright
        // background to exercise plane offsets and large sums of squares.
        for channels in 1..=4 {
            let spec = ImageSpec::new(
                ImageLayout::Chw,
                &[channels, 132, 135],
                "uint16",
                ImageEncoding::default(),
            )
            .unwrap();
            let mut bytes = vec![255; channels as usize * 132 * 135 * 2];
            let last = (channels as usize - 1) * 132 * 135;
            for y in 2..130 {
                let offset = (last + y * 135 + 3) * 2;
                bytes[offset..offset + 2].copy_from_slice(&0u16.to_ne_bytes());
            }
            for size in [127, 128] {
                let std = spec.tile_max_channel_std(&bytes, 2, 3, size);
                assert!(std > 0.0);
                assert!(spec.tile_passes(&bytes, 2, 3, size, std));
                assert!(!spec.tile_passes(&bytes, 2, 3, size, std.next_up()));
            }
        }
    }

    #[test]
    fn pyramidal_rescale_tile_std_gate_drops_barren_tiles() {
        // 4x64x64 frame: flat zero everywhere except a high-contrast pattern in top-left 16x16.
        let (c, h, w) = (4usize, 64usize, 64usize);
        let mut bytes = vec![0u8; c * h * w * 2];
        for y in 0..16 {
            for x in 0..16 {
                let val: u16 = if (x + y) % 2 == 0 { 60000 } else { 0 };
                let idx = (y * w + x) * 2;
                bytes[idx..idx + 2].copy_from_slice(&val.to_ne_bytes());
            }
        }
        let spec = ImageSpec::new(
            ImageLayout::Chw,
            &[c as u64, h as u64, w as u64],
            "uint16",
            ImageEncoding::default(),
        )
        .unwrap();
        let pyramid = PyramidalRescaleConfig {
            img_size: 16,
            multicrop_min_tile_std: 0.05,
        };
        let out = spec
            .collect_tiles(bytes, pyramid, ImageEncoding::default(), "fov1", usize::MAX)
            .unwrap();
        let ids: Vec<&str> = out.iter().map(|(id, _)| id.as_str()).collect();
        // Full overview + 1 foreground 32x32 tile (r0_c0) + 1 foreground 16x16 tile (r0_c0).
        assert_eq!(ids, vec!["fov1#full", "fov1#s32_r0_c0", "fov1#s16_r0_c0"]);
    }

    #[test]
    fn pyramidal_rescale_exact_size_and_too_small() {
        let spec = ImageSpec::new(
            ImageLayout::Chw,
            &[2, 16, 16],
            "uint8",
            ImageEncoding::default(),
        )
        .unwrap();
        let bytes = vec![128u8; 2 * 16 * 16];
        let pyramid = PyramidalRescaleConfig {
            img_size: 16,
            multicrop_min_tile_std: -1.0,
        };
        let out = spec
            .collect_tiles(
                bytes,
                pyramid,
                ImageEncoding::default(),
                "exact",
                usize::MAX,
            )
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "exact#s16_r0_c0");

        let small = ImageSpec::new(
            ImageLayout::Chw,
            &[2, 8, 16],
            "uint8",
            ImageEncoding::default(),
        )
        .unwrap();
        let err = small.collect_tiles(
            vec![0u8; 2 * 8 * 16],
            pyramid,
            ImageEncoding::default(),
            "sm",
            usize::MAX,
        );
        assert!(err.is_err());
    }

    #[test]
    fn pyramidal_rescale_supports_float32_3ch_and_4ch() {
        for channels in [3usize, 4usize] {
            let (h, w) = (32usize, 32usize);
            let mut bytes = Vec::with_capacity(channels * h * w * 4);
            for ch in 0..channels {
                for y in 0..h {
                    for x in 0..w {
                        let val = if (x + y) % 2 == 0 {
                            (ch + 1) as f32 * 0.25
                        } else {
                            0.0_f32
                        };
                        bytes.extend_from_slice(&val.to_ne_bytes());
                    }
                }
            }
            let spec = ImageSpec::new(
                ImageLayout::Chw,
                &[channels as u64, h as u64, w as u64],
                "float32",
                ImageEncoding::default(),
            )
            .unwrap();
            let pyramid = PyramidalRescaleConfig {
                img_size: 16,
                multicrop_min_tile_std: 0.05,
            };
            let out = spec
                .collect_tiles(
                    bytes,
                    pyramid,
                    ImageEncoding::default(),
                    "f32fov",
                    usize::MAX,
                )
                .unwrap();
            // 1 full + 4 native 16x16 tiles = 5 samples.
            assert_eq!(out.len(), 5);
            for (_, payload) in &out {
                assert_eq!((payload.width, payload.height), (16, 16));
                assert_eq!(payload.channels, channels as i8);
                assert_eq!(payload.bit_depth, 32);
            }
        }
    }
}
