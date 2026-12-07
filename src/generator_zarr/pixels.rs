//! Interpret a selected Zarr sample as pixels for the shared image pipeline.
use image::{ColorType, DynamicImage, ImageDecoder, ImageError, ImageResult};
use serde::Deserialize;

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
