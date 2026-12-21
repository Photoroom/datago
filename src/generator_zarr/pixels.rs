//! Interpret a selected Zarr sample as pixels for the shared image pipeline.
use crate::image_processing::ImageEncoding;
use image::{ColorType, DynamicImage, ImageDecoder, ImageError, ImageResult};
use serde::Deserialize;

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

    pub(super) fn decode(self, bytes: &[u8]) -> ImageResult<DynamicImage> {
        DynamicImage::from_decoder(ZarrPixels { spec: self, bytes })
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
                let offset = c * channel_bytes;
                for (value, pixel) in plane
                    .chunks_exact(channel_bytes)
                    .zip(dst.chunks_exact_mut(pixel_bytes))
                {
                    pixel[offset..offset + channel_bytes].copy_from_slice(value);
                }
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
    use crate::image_processing::EncodeFormat;
    use image::GenericImageView;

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
