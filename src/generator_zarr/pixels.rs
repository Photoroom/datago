//! Interpret a selected Zarr sample as pixels for the shared image pipeline.
use crate::image_processing::{
    center_crop_resize_options, image_to_payload, ARAwareTransform, ImageEncoding,
    PyramidalRescaleConfig,
};
use crate::structs::ImagePayload;
use fast_image_resize as fr;
use image::{ColorType, DynamicImage, ImageDecoder, ImageError, ImageResult};
use serde::Deserialize;
use std::sync::Arc;

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum ImageLayout {
    #[default]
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
    pub(super) fn new(layout: ImageLayout, shape: &[u64], dtype: &str) -> Result<Self, String> {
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
        Ok(Self {
            width: dimension(width)?,
            height: dimension(height)?,
            color,
            layout,
        })
    }

    pub(super) async fn to_pyramidal_payloads(
        self,
        bytes: Vec<u8>,
        pyramid: PyramidalRescaleConfig,
        encoding: ImageEncoding,
        base_id: String,
    ) -> ImageResult<Vec<(String, ImagePayload)>> {
        // Run CPU-heavy Lanczos3 resizes and tile std scans on Tokio's blocking pool
        // so async worker threads stay free to poll in-flight S3 I/O futures.
        let raw_tiles = tokio::task::spawn_blocking(move || {
            self.build_pyramidal_raw_tiles(&bytes, pyramid, &base_id)
        })
        .await
        .map_err(|e| {
            ImageError::IoError(std::io::Error::other(format!("pyramidal task: {e}")))
        })??;

        let channels = usize::from(self.color.channel_count());
        let bit_depth = usize::from(self.color.bits_per_pixel()) / channels;
        let mut results = Vec::with_capacity(raw_tiles.len());
        for (tile_id, data) in raw_tiles {
            let payload = self
                .finish_pyramidal_payload(data, pyramid.img_size, channels, bit_depth, encoding)
                .await?;
            results.push((tile_id, payload));
        }
        Ok(results)
    }

    fn build_pyramidal_raw_tiles(
        self,
        bytes: &[u8],
        pyramid: PyramidalRescaleConfig,
        base_id: &str,
    ) -> ImageResult<Vec<(String, Vec<u8>)>> {
        let img_size = pyramid.img_size;
        if self.width < img_size || self.height < img_size {
            return Err(ImageError::IoError(std::io::Error::other(format!(
                "Zarr frame {}x{} is smaller than pyramidal img_size {img_size}",
                self.width, self.height
            ))));
        }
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

        let mut results = Vec::new();
        let emit_full = self.width > img_size || self.height > img_size;
        if emit_full {
            let options = center_crop_resize_options().use_alpha(false);
            let data = self.resize_raw(
                bytes,
                pixel_type,
                plane_pixel_type,
                img_size,
                &options,
                &mut resizer,
                dst_plane.as_mut(),
            )?;
            results.push((format!("{base_id}#full"), data));
        }

        // Collect power-of-two tile sizes from img_size up to min(width, height).
        let min_side = self.width.min(self.height);
        let mut scales = Vec::new();
        let mut tile_size = img_size;
        while tile_size <= min_side {
            let ny = self.height / tile_size;
            let nx = self.width / tile_size;
            if tile_size == img_size || ny * nx > 1 {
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
                    let top = top0 + iy * tile_size;
                    let left = left0 + ix * tile_size;
                    if pyramid.multicrop_min_tile_std > 0.0
                        && self.tile_max_channel_std(bytes, top, left, tile_size)
                            < f64::from(pyramid.multicrop_min_tile_std)
                    {
                        continue;
                    }
                    let data = if tile_size == img_size {
                        self.extract_tile_hwc(bytes, top, left, img_size)
                    } else {
                        let options = fr::ResizeOptions::new()
                            .resize_alg(fr::ResizeAlg::Convolution(fr::FilterType::Lanczos3))
                            .crop(
                                f64::from(left),
                                f64::from(top),
                                f64::from(tile_size),
                                f64::from(tile_size),
                            )
                            .use_alpha(false);
                        self.resize_raw(
                            bytes,
                            pixel_type,
                            plane_pixel_type,
                            img_size,
                            &options,
                            &mut resizer,
                            dst_plane.as_mut(),
                        )?
                    };
                    results.push((format!("{base_id}#s{tile_size}_r{iy}_c{ix}"), data));
                }
            }
        }
        Ok(results)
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

    #[allow(clippy::too_many_arguments)]
    fn resize_raw(
        self,
        bytes: &[u8],
        pixel_type: fr::PixelType,
        plane_pixel_type: fr::PixelType,
        dst_size: u32,
        options: &fr::ResizeOptions,
        resizer: &mut fr::Resizer,
        dst_plane: Option<&mut fr::images::Image<'static>>,
    ) -> ImageResult<Vec<u8>> {
        let channels = usize::from(self.color.channel_count());
        let pixel_bytes = usize::from(self.color.bytes_per_pixel());
        if channels == 1 || matches!(self.layout, ImageLayout::Hwc) {
            let src = fr::images::ImageRef::new(self.width, self.height, bytes, pixel_type)
                .map_err(std::io::Error::other)?;
            let mut dst = fr::images::Image::new(dst_size, dst_size, pixel_type);
            resizer
                .resize(&src, &mut dst, options)
                .map_err(std::io::Error::other)?;
            Ok(dst.into_vec())
        } else {
            let channel_bytes = pixel_bytes / channels;
            let plane_len = bytes.len() / channels;
            let dst_plane = dst_plane.expect("planar resize requires scratch dst_plane");
            let mut out = vec![0u8; dst_size as usize * dst_size as usize * pixel_bytes];
            for (c, plane) in bytes.chunks_exact(plane_len).enumerate() {
                let src =
                    fr::images::ImageRef::new(self.width, self.height, plane, plane_pixel_type)
                        .map_err(std::io::Error::other)?;
                resizer
                    .resize(&src, dst_plane, options)
                    .map_err(std::io::Error::other)?;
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
                let offset = c * channel_bytes;
                for y in 0..s {
                    let src_row_start = ((top + y) * w + left) * channel_bytes;
                    let src_row = &plane[src_row_start..src_row_start + s * channel_bytes];
                    let dst_row_start = y * s * pixel_bytes;
                    let dst_row = &mut out[dst_row_start..dst_row_start + s * pixel_bytes];
                    interleave_plane(src_row, dst_row, c, pixel_bytes, channel_bytes);
                }
                let _ = offset;
            }
        }
        out
    }

    /// Max per-channel population std in [0, 1] full-scale units over a tile.
    fn tile_max_channel_std(self, bytes: &[u8], top: u32, left: u32, tile_size: u32) -> f64 {
        let channels = usize::from(self.color.channel_count());
        let pixel_bytes = usize::from(self.color.bytes_per_pixel());
        let channel_bytes = pixel_bytes / channels;
        let scale = match channel_bytes {
            1 => 255.0_f64,
            2 => 65535.0_f64,
            _ => 2.0_f64,
        };
        let step = if tile_size >= 128 && tile_size.is_multiple_of(4) {
            4usize
        } else {
            1usize
        };
        let w = self.width as usize;
        let s = tile_size as usize;
        let top = top as usize;
        let left = left as usize;
        let samples_per_axis = s / step;
        let count = (samples_per_axis * samples_per_axis) as f64;
        let mut max_std = 0.0_f64;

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

        if channels == 1 || matches!(self.layout, ImageLayout::Hwc) {
            for c in 0..channels {
                let mut sum = 0.0_f64;
                let mut sum_sq = 0.0_f64;
                let ch_off = c * channel_bytes;
                for y in (top..top + s).step_by(step) {
                    let row = y * w;
                    for x in (left..left + s).step_by(step) {
                        let v = read_val(bytes, (row + x) * pixel_bytes + ch_off);
                        sum += v;
                        sum_sq += v * v;
                    }
                }
                let mean = sum / count;
                let std = (sum_sq / count - mean * mean).max(0.0).sqrt() / scale;
                max_std = max_std.max(std);
            }
        } else {
            let plane_len = bytes.len() / channels;
            for plane in bytes.chunks_exact(plane_len) {
                let mut sum = 0.0_f64;
                let mut sum_sq = 0.0_f64;
                for y in (top..top + s).step_by(step) {
                    let row = y * w;
                    for x in (left..left + s).step_by(step) {
                        let v = read_val(plane, (row + x) * channel_bytes);
                        sum += v;
                        sum_sq += v * v;
                    }
                }
                let mean = sum / count;
                let std = (sum_sq / count - mean * mean).max(0.0).sqrt() / scale;
                max_std = max_std.max(std);
            }
        }
        max_std
    }

    async fn finish_pyramidal_payload(
        self,
        data: Vec<u8>,
        size: u32,
        channels: usize,
        bit_depth: usize,
        encoding: ImageEncoding,
    ) -> ImageResult<ImagePayload> {
        if !encoding.encode_images && !encoding.img_to_rgb8 {
            return Ok(ImagePayload {
                data: Arc::new(data),
                original_height: self.height as usize,
                original_width: self.width as usize,
                height: size as usize,
                width: size as usize,
                channels: channels as i8,
                bit_depth,
                is_encoded: false,
            });
        }
        let tile_spec = ImageSpec {
            width: size,
            height: size,
            color: self.color,
            layout: ImageLayout::Hwc,
        };
        let image = tile_spec.decode(&data)?;
        let mut payload = image_to_payload(image, &None, &String::new(), encoding).await?;
        payload.original_height = self.height as usize;
        payload.original_width = self.width as usize;
        Ok(payload)
    }

    pub(super) async fn to_payload(
        self,
        bytes: Vec<u8>,
        transform: &Arc<Option<ARAwareTransform>>,
        encoding: ImageEncoding,
    ) -> ImageResult<ImagePayload> {
        let tfm = transform.clone();
        let raw_attempt = tokio::task::spawn_blocking(move || {
            match self.try_raw_payload(&bytes, tfm.as_ref().as_ref(), encoding) {
                Some(result) => Ok(result),
                None => Err(bytes),
            }
        })
        .await
        .map_err(|e| ImageError::IoError(std::io::Error::other(format!("resize task: {e}"))))?;
        match raw_attempt {
            Ok(result) => result,
            Err(bytes) => {
                let image = self.decode(&bytes)?;
                image_to_payload(image, transform, &String::new(), encoding).await
            }
        }
    }

    // Resize raw U8/U16 buffers directly into ImagePayload without an intermediate
    // DynamicImage allocation or full-resolution CHW->HWC transpose.
    fn try_raw_payload(
        self,
        bytes: &[u8],
        transform: Option<&ARAwareTransform>,
        encoding: ImageEncoding,
    ) -> Option<ImageResult<ImagePayload>> {
        if encoding.encode_images || encoding.img_to_rgb8 {
            return None;
        }
        let (pixel_type, plane_pixel_type) = match self.color {
            ColorType::L8 => (fr::PixelType::U8, fr::PixelType::U8),
            ColorType::La8 => (fr::PixelType::U8x2, fr::PixelType::U8),
            ColorType::Rgb8 => (fr::PixelType::U8x3, fr::PixelType::U8),
            ColorType::Rgba8 => (fr::PixelType::U8x4, fr::PixelType::U8),
            ColorType::L16 => (fr::PixelType::U16, fr::PixelType::U16),
            ColorType::La16 => (fr::PixelType::U16x2, fr::PixelType::U16),
            ColorType::Rgb16 => (fr::PixelType::U16x3, fr::PixelType::U16),
            ColorType::Rgba16 => (fr::PixelType::U16x4, fr::PixelType::U16),
            _ => return None,
        };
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

        let channels = usize::from(self.color.channel_count());
        let bit_depth = usize::from(self.color.bits_per_pixel()) / channels;
        // Zarr channels are independent planes, not alpha-premultiplied RGBA.
        let options = center_crop_resize_options().use_alpha(false);
        let mut resizer = fr::Resizer::new();

        let data = if channels == 1 || matches!(self.layout, ImageLayout::Hwc) {
            let src = match fr::images::ImageRef::new(self.width, self.height, bytes, pixel_type) {
                Ok(src) => src,
                Err(e) => return Some(Err(ImageError::IoError(std::io::Error::other(e)))),
            };
            let mut dst = fr::images::Image::new(dst_w, dst_h, pixel_type);
            if let Err(e) = resizer.resize(&src, &mut dst, &options) {
                return Some(Err(ImageError::IoError(std::io::Error::other(e))));
            }
            dst.into_vec()
        } else {
            // Resize each contiguous CHW plane first, then interleave the smaller output.
            let channel_bytes = pixel_bytes / channels;
            let plane_len = expected_len / channels;
            let mut dst_plane = fr::images::Image::new(dst_w, dst_h, plane_pixel_type);
            let mut out = vec![0u8; dst_w as usize * dst_h as usize * pixel_bytes];
            for (c, plane) in bytes.chunks_exact(plane_len).enumerate() {
                let src = match fr::images::ImageRef::new(
                    self.width,
                    self.height,
                    plane,
                    plane_pixel_type,
                ) {
                    Ok(src) => src,
                    Err(e) => return Some(Err(ImageError::IoError(std::io::Error::other(e)))),
                };
                if let Err(e) = resizer.resize(&src, &mut dst_plane, &options) {
                    return Some(Err(ImageError::IoError(std::io::Error::other(e))));
                }
                interleave_plane(dst_plane.buffer(), &mut out, c, pixel_bytes, channel_bytes);
            }
            out
        };

        Some(Ok(ImagePayload {
            data: Arc::new(data),
            original_height: self.height as usize,
            original_width: self.width as usize,
            height: dst_h as usize,
            width: dst_w as usize,
            channels: channels as i8,
            bit_depth,
            is_encoded: false,
        }))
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

    #[tokio::test]
    async fn planar_chw_u16_fast_path_matches_dynamic_image_resize() {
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
        let spec =
            ImageSpec::new(ImageLayout::Chw, &[c as u64, h as u64, w as u64], "uint16").unwrap();
        let tfm = Arc::new(square_transform(24));
        let enc = ImageEncoding::default();

        let fast = spec.to_payload(bytes.clone(), &tfm, enc).await.unwrap();
        let reference = image_to_payload(spec.decode(&bytes).unwrap(), &tfm, &String::new(), enc)
            .await
            .unwrap();

        assert_eq!(fast.width, reference.width);
        assert_eq!(fast.height, reference.height);
        assert_eq!(fast.original_width, reference.original_width);
        assert_eq!(fast.original_height, reference.original_height);
        assert_eq!(fast.channels, reference.channels);
        assert_eq!(fast.bit_depth, reference.bit_depth);
        assert_eq!(fast.data.as_slice(), reference.data.as_slice());
    }

    #[tokio::test]
    async fn planar_chw_and_hwc_4ch_u16_resize_independently_of_channel_3() {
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
        let tfm = Arc::new(square_transform(24));
        let enc = ImageEncoding::default();
        let chw_spec =
            ImageSpec::new(ImageLayout::Chw, &[c as u64, h as u64, w as u64], "uint16").unwrap();
        let hwc_spec =
            ImageSpec::new(ImageLayout::Hwc, &[h as u64, w as u64, c as u64], "uint16").unwrap();

        let from_chw = chw_spec.to_payload(chw, &tfm, enc).await.unwrap();
        let from_hwc = hwc_spec.to_payload(hwc, &tfm, enc).await.unwrap();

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
    }

    #[tokio::test]
    async fn pyramidal_rescale_emits_full_plus_intermediate_plus_native_tiles() {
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
        let spec =
            ImageSpec::new(ImageLayout::Chw, &[c as u64, h as u64, w as u64], "uint16").unwrap();
        let pyramid = PyramidalRescaleConfig {
            img_size: 16,
            multicrop_min_tile_std: -1.0,
        };
        let out = spec
            .to_pyramidal_payloads(bytes, pyramid, ImageEncoding::default(), "fov0".into())
            .await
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

    #[tokio::test]
    async fn pyramidal_rescale_tile_std_gate_drops_barren_tiles() {
        // 4x64x64 frame: flat zero everywhere except a high-contrast pattern in top-left 16x16.
        let (c, h, w) = (4usize, 64usize, 64usize);
        let mut bytes = vec![0u8; c * h * w * 2];
        let plane_len = h * w * 2;
        for y in 0..16 {
            for x in 0..16 {
                let val: u16 = if (x + y) % 2 == 0 { 60000 } else { 0 };
                let idx = (y * w + x) * 2;
                bytes[idx..idx + 2].copy_from_slice(&val.to_ne_bytes());
            }
        }
        let _ = plane_len;
        let spec =
            ImageSpec::new(ImageLayout::Chw, &[c as u64, h as u64, w as u64], "uint16").unwrap();
        let pyramid = PyramidalRescaleConfig {
            img_size: 16,
            multicrop_min_tile_std: 0.05,
        };
        let out = spec
            .to_pyramidal_payloads(bytes, pyramid, ImageEncoding::default(), "fov1".into())
            .await
            .unwrap();
        let ids: Vec<&str> = out.iter().map(|(id, _)| id.as_str()).collect();
        // Full overview + 1 foreground 32x32 tile (r0_c0) + 1 foreground 16x16 tile (r0_c0).
        assert_eq!(ids, vec!["fov1#full", "fov1#s32_r0_c0", "fov1#s16_r0_c0"]);
    }

    #[tokio::test]
    async fn pyramidal_rescale_exact_size_and_too_small() {
        let spec = ImageSpec::new(ImageLayout::Chw, &[2, 16, 16], "uint8").unwrap();
        let bytes = vec![128u8; 2 * 16 * 16];
        let pyramid = PyramidalRescaleConfig {
            img_size: 16,
            multicrop_min_tile_std: -1.0,
        };
        let out = spec
            .to_pyramidal_payloads(bytes, pyramid, ImageEncoding::default(), "exact".into())
            .await
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "exact#s16_r0_c0");

        let small = ImageSpec::new(ImageLayout::Chw, &[2, 8, 16], "uint8").unwrap();
        let err = small
            .to_pyramidal_payloads(
                vec![0u8; 2 * 8 * 16],
                pyramid,
                ImageEncoding::default(),
                "sm".into(),
            )
            .await;
        assert!(err.is_err());
    }

    #[tokio::test]
    async fn pyramidal_rescale_supports_float32_3ch_and_4ch() {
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
            )
            .unwrap();
            let pyramid = PyramidalRescaleConfig {
                img_size: 16,
                multicrop_min_tile_std: 0.05,
            };
            let out = spec
                .to_pyramidal_payloads(bytes, pyramid, ImageEncoding::default(), "f32fov".into())
                .await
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
