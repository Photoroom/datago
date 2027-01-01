//! Interpret a selected Zarr sample as pixels for the shared image pipeline.
use crate::image_processing::{
    center_crop_resize_options, image_to_payload_with_alpha, ARAwareTransform, ImageEncoding,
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
}
