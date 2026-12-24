use crate::structs::ImagePayload;
use fast_image_resize as fr;
use fast_image_resize::images::Image;
use fast_image_resize::{IntoImageView, ResizeOptions, Resizer};
use image::ImageEncoder;
use image::Pixel;
use log::debug;
use serde::Deserialize;
use serde::Serialize;
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

/// A malformed image may panic inside a decoder. Treat it as an unreadable
/// image, without hiding panics in the surrounding worker or transformation code.
pub(crate) fn decode_image<T>(
    decode: impl FnOnce() -> image::ImageResult<T> + std::panic::UnwindSafe,
) -> image::ImageResult<T> {
    std::panic::catch_unwind(decode).unwrap_or_else(|panic| {
        Err(image::ImageError::IoError(std::io::Error::other(format!(
            "decoder panicked: {}",
            crate::error::panic_message(panic)
        ))))
    })
}
// --- Sample data structures - these will be exposed to the Python world ---------------------------------------------------------------------------------------------------------------------------------------------------------------

const DEFAULT_JPEG_QUALITY: u8 = 92;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "lowercase")]
pub enum EncodeFormat {
    #[default]
    Png,
    Jpeg,
}

#[derive(Debug, Clone, Copy)]
pub struct ImageEncoding {
    pub encode_images: bool,
    pub img_to_rgb8: bool,
    pub encode_format: EncodeFormat,
    pub jpeg_quality: u8,
}

impl Default for ImageEncoding {
    fn default() -> Self {
        ImageEncoding {
            encode_images: false,
            img_to_rgb8: false,
            encode_format: EncodeFormat::default(),
            jpeg_quality: DEFAULT_JPEG_QUALITY,
        }
    }
}

impl ImageEncoding {
    /// Validate that `color` can be encoded under these settings.
    pub fn check_color(&self, color: image::ColorType) -> Result<(), String> {
        if !self.encode_images || self.img_to_rgb8 {
            return Ok(());
        }
        let supported = match self.encode_format {
            EncodeFormat::Png => matches!(
                color,
                image::ColorType::L8
                    | image::ColorType::La8
                    | image::ColorType::Rgb8
                    | image::ColorType::Rgba8
                    | image::ColorType::L16
                    | image::ColorType::La16
                    | image::ColorType::Rgb16
                    | image::ColorType::Rgba16
            ),
            EncodeFormat::Jpeg => matches!(color, image::ColorType::L8 | image::ColorType::Rgb8),
        };
        if supported {
            Ok(())
        } else {
            Err(format!(
                "{:?} encoding does not support {color:?} images without image_to_rgb8",
                self.encode_format
            ))
        }
    }
}

/// Expand each image into multi-scale tiles (`#full`, intermediate power-of-two
/// scales, and native `img_size` tiles). Note that client `limit` counts emitted
/// tiles rather than source items.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct PyramidalRescaleConfig {
    pub img_size: u32,

    #[serde(default = "default_multicrop_min_tile_std")]
    pub multicrop_min_tile_std: f32,
}

fn default_multicrop_min_tile_std() -> f32 {
    -1.0
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ImageTransformConfig {
    #[serde(default)]
    pub crop_and_resize: bool,

    #[serde(default)]
    pub default_image_size: u32,

    #[serde(default)]
    pub downsampling_ratio: u32,

    #[serde(default)]
    pub min_aspect_ratio: f64,

    #[serde(default)]
    pub max_aspect_ratio: f64,

    #[serde(default)]
    pub pre_encode_images: bool,

    #[serde(default)]
    pub image_to_rgb8: bool, // Convert all images to RGB 8 bits format

    #[serde(default)]
    pub encode_format: EncodeFormat,

    #[serde(default = "default_jpeg_quality")]
    pub jpeg_quality: u8, // 0-100, default 92

    #[serde(default)]
    pub pyramidal_rescale: Option<PyramidalRescaleConfig>,
}

fn default_jpeg_quality() -> u8 {
    DEFAULT_JPEG_QUALITY
}

impl ImageTransformConfig {
    pub fn get_ar_aware_transform(&self) -> ARAwareTransform {
        assert!(
            self.crop_and_resize,
            "Crop and resize must be enabled to create ARAwareTransform"
        );
        assert!(
            self.default_image_size > 0,
            "Default image size must be greater than 0"
        );
        assert!(
            self.downsampling_ratio > 0,
            "Downsampling ratio must be greater than 0"
        );
        assert!(
            self.min_aspect_ratio > 0.0 && self.max_aspect_ratio >= self.min_aspect_ratio,
            "Aspect ratio constraints are invalid"
        );

        let target_image_sizes = build_image_size_list(
            self.default_image_size,
            self.downsampling_ratio,
            self.min_aspect_ratio,
            self.max_aspect_ratio,
        );

        debug!("Cropping and resizing images. Target image sizes:\n{target_image_sizes:?}\n");

        let mut aspect_ratio_to_size = std::collections::HashMap::new();
        for img_size in &target_image_sizes {
            let aspect_ratio = format!("{:.3}", img_size.0 as f64 / img_size.1 as f64);
            aspect_ratio_to_size.insert(aspect_ratio, *img_size);
        }

        let mut aspect_ratios: Vec<(f64, String)> = aspect_ratio_to_size
            .keys()
            .filter_map(|k| k.parse::<f64>().ok().map(|f| (f, k.clone())))
            .collect();
        aspect_ratios.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        ARAwareTransform {
            aspect_ratio_to_size,
            aspect_ratios,
        }
    }
}

#[derive(Clone)]
pub struct ARAwareTransform {
    aspect_ratio_to_size: HashMap<String, (u32, u32)>,
    // Cache for fast aspect ratio lookups
    aspect_ratios: Vec<(f64, String)>,
}

pub fn aspect_ratio_to_str(size: (u32, u32)) -> String {
    let ar_str = format!("{:.3}", size.0 as f64 / size.1 as f64);
    ar_str
}

fn u16_pixels(buffer: &[u8]) -> Vec<u16> {
    buffer
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_ne_bytes)
        .collect()
}

fn image_to_dyn_image(dst_image: Image<'static>) -> image::DynamicImage {
    // Convert the fast_image_resize::Image back to image::DynamicImage
    let width = dst_image.width();
    let height = dst_image.height();

    match dst_image.pixel_type() {
        fr::PixelType::U8x3 => {
            let img_buffer =
                image::RgbImage::from_raw(width, height, dst_image.into_vec()).unwrap();
            image::DynamicImage::ImageRgb8(img_buffer)
        }
        fr::PixelType::U8x4 => {
            let img_buffer =
                image::RgbaImage::from_raw(width, height, dst_image.into_vec()).unwrap();
            image::DynamicImage::ImageRgba8(img_buffer)
        }
        fr::PixelType::U8x2 => {
            let img_buffer =
                image::GrayAlphaImage::from_raw(width, height, dst_image.into_vec()).unwrap();
            image::DynamicImage::ImageLumaA8(img_buffer)
        }
        fr::PixelType::U8 => {
            let img_buffer =
                image::GrayImage::from_raw(width, height, dst_image.into_vec()).unwrap();
            image::DynamicImage::ImageLuma8(img_buffer)
        }
        fr::PixelType::U16 => {
            let img_buffer =
                image::ImageBuffer::from_raw(width, height, u16_pixels(dst_image.buffer()))
                    .unwrap();
            image::DynamicImage::ImageLuma16(img_buffer)
        }
        fr::PixelType::U16x2 => {
            let img_buffer =
                image::ImageBuffer::from_raw(width, height, u16_pixels(dst_image.buffer()))
                    .unwrap();
            image::DynamicImage::ImageLumaA16(img_buffer)
        }
        fr::PixelType::U16x3 => {
            let img_buffer =
                image::ImageBuffer::from_raw(width, height, u16_pixels(dst_image.buffer()))
                    .unwrap();
            image::DynamicImage::ImageRgb16(img_buffer)
        }
        fr::PixelType::U16x4 => {
            let img_buffer =
                image::ImageBuffer::from_raw(width, height, u16_pixels(dst_image.buffer()))
                    .unwrap();
            image::DynamicImage::ImageRgba16(img_buffer)
        }
        _ => panic!("Unsupported pixel type: {:?}", dst_image.pixel_type()),
    }
}

/// Converts a DynamicImage to RGB8 format.
/// For images with an alpha channel, composites onto a gray (128, 128, 128) background.
/// For other formats (grayscale, etc.), uses default conversion.
fn convert_to_rgb8(image: image::DynamicImage) -> image::RgbImage {
    match image.color() {
        image::ColorType::Rgb8 => image.into_rgb8(),
        color if color.has_alpha() => {
            // Composite alpha-bearing images onto gray background
            let rgba_img = image.into_rgba8();
            let (width, height) = rgba_img.dimensions();

            // Create gray background pixel (fully opaque)
            let bg_pixel = image::Rgba([128u8, 128u8, 128u8, 255u8]);

            // Composite each pixel onto the gray background
            image::ImageBuffer::from_fn(width, height, |x, y| {
                let mut pixel = bg_pixel;
                pixel.blend(rgba_img.get_pixel(x, y));
                image::Rgb([pixel[0], pixel[1], pixel[2]])
            })
        }
        _ => {
            // For grayscale and other formats, use default conversion
            image.into_rgb8()
        }
    }
}

fn build_image_size_list(
    default_image_size: u32,
    downsampling_ratio: u32,
    min_aspect_ratio: f64,
    max_aspect_ratio: f64,
) -> Vec<(u32, u32)> {
    let patch_size = default_image_size / downsampling_ratio;
    let patch_size_sq = (patch_size * patch_size) as f64;
    let mut img_sizes: Vec<(u32, u32)> = Vec::new();

    let min_patch_w = (patch_size_sq * min_aspect_ratio).sqrt().ceil() as u32;
    let max_patch_w = (patch_size_sq * max_aspect_ratio).sqrt().floor() as u32;

    for patch_w in min_patch_w..=max_patch_w {
        let patch_h = (patch_size_sq / patch_w as f64).floor() as u32;
        let img_w = patch_w * downsampling_ratio;
        let img_h = patch_h * downsampling_ratio;
        img_sizes.push((img_w, img_h));
    }

    let min_patch_h = (patch_size_sq / max_aspect_ratio).sqrt().ceil() as u32;
    let max_patch_h = (patch_size_sq / min_aspect_ratio).sqrt().floor() as u32;

    for patch_h in min_patch_h..=max_patch_h {
        let patch_w = (patch_size_sq / patch_h as f64).floor() as u32;
        let img_w = patch_w * downsampling_ratio;
        let img_h = patch_h * downsampling_ratio;
        img_sizes.push((img_w, img_h));
    }

    img_sizes
}

impl ARAwareTransform {
    pub fn get_closest_aspect_ratio(&self, image_width: i32, image_height: i32) -> String {
        if self.aspect_ratios.is_empty() {
            panic!("Aspect ratio to size map is empty");
        }

        let target_ar = image_width as f64 / image_height as f64;

        // Binary search for closest aspect ratio
        match self
            .aspect_ratios
            .binary_search_by(|&(ar, _)| ar.partial_cmp(&target_ar).unwrap())
        {
            Ok(idx) => self.aspect_ratios[idx].1.clone(),
            Err(idx) => {
                if idx == 0 {
                    self.aspect_ratios[0].1.clone()
                } else if idx == self.aspect_ratios.len() {
                    self.aspect_ratios[self.aspect_ratios.len() - 1].1.clone()
                } else {
                    // Choose the closer of the two adjacent ratios
                    let left_diff = (target_ar - self.aspect_ratios[idx - 1].0).abs();
                    let right_diff = (self.aspect_ratios[idx].0 - target_ar).abs();
                    if left_diff < right_diff {
                        self.aspect_ratios[idx - 1].1.clone()
                    } else {
                        self.aspect_ratios[idx].1.clone()
                    }
                }
            }
        }
    }

    pub(crate) fn target_size(
        &self,
        width: u32,
        height: u32,
        aspect_ratio_input: Option<&str>,
    ) -> (u32, u32) {
        let closest;
        let aspect_ratio = match aspect_ratio_input {
            Some(ar) => ar,
            None => {
                closest = self.get_closest_aspect_ratio(width as i32, height as i32);
                closest.as_str()
            }
        };
        *self
            .aspect_ratio_to_size
            .get(aspect_ratio)
            .expect("Aspect ratio not found in aspect ratio to size map")
    }

    pub async fn crop_and_resize(
        &self,
        image: &image::DynamicImage,
        aspect_ratio_input: Option<&String>,
    ) -> image::DynamicImage {
        self.crop_and_resize_with_alpha(image, aspect_ratio_input, true)
            .await
    }

    pub(crate) async fn crop_and_resize_with_alpha(
        &self,
        image: &image::DynamicImage,
        aspect_ratio_input: Option<&String>,
        use_alpha: bool,
    ) -> image::DynamicImage {
        let target_size = self.target_size(
            image.width(),
            image.height(),
            aspect_ratio_input.map(String::as_str),
        );
        if image.width() == target_size.0 && image.height() == target_size.1 {
            return image.clone();
        }
        let image_pixel_type = image.pixel_type().unwrap();
        if matches!(
            image_pixel_type,
            fr::PixelType::U8
                | fr::PixelType::U8x2
                | fr::PixelType::U8x3
                | fr::PixelType::U8x4
                | fr::PixelType::U16
                | fr::PixelType::U16x2
                | fr::PixelType::U16x3
                | fr::PixelType::U16x4
        ) {
            let mut dst_image = Image::new(target_size.0, target_size.1, image_pixel_type);
            let mut resizer = Resizer::new();
            resizer
                .resize(
                    image,
                    &mut dst_image,
                    &center_crop_resize_options().use_alpha(use_alpha),
                )
                .unwrap();
            image_to_dyn_image(dst_image)
        } else {
            image.resize_to_fill(
                target_size.0,
                target_size.1,
                image::imageops::FilterType::Lanczos3,
            )
        }
    }
}

pub(crate) fn center_crop_resize_options() -> ResizeOptions {
    ResizeOptions::new()
        .resize_alg(fr::ResizeAlg::Convolution(fr::FilterType::Lanczos3))
        .fit_into_destination(Some((0.5, 0.5)))
}

// ------------------------------------------------------------------------
pub async fn image_to_payload(
    image: image::DynamicImage,
    img_tfm: &Option<ARAwareTransform>,
    aspect_ratio: &String,
    encoding: ImageEncoding,
) -> Result<ImagePayload, image::ImageError> {
    image_to_payload_with_alpha(image, img_tfm, aspect_ratio, encoding, true).await
}

pub(crate) async fn image_to_payload_with_alpha(
    mut image: image::DynamicImage,
    img_tfm: &Option<ARAwareTransform>,
    aspect_ratio: &String,
    encoding: ImageEncoding,
    use_alpha: bool,
) -> Result<ImagePayload, image::ImageError> {
    let original_height = image.height() as usize;
    let original_width = image.width() as usize;
    // Optionally transform the additional image in the same way the main image was
    if let Some(img_tfm) = img_tfm {
        let aspect_ratio_input = if aspect_ratio.is_empty() {
            None
        } else {
            Some(aspect_ratio)
        };
        image = img_tfm
            .crop_and_resize_with_alpha(&image, aspect_ratio_input, use_alpha)
            .await;
    }

    finish_image_payload(image, encoding, original_width, original_height)
}

pub(crate) fn finish_image_payload(
    mut image: image::DynamicImage,
    encoding: ImageEncoding,
    original_width: usize,
    original_height: usize,
) -> image::ImageResult<ImagePayload> {
    let mut channels = image.color().channel_count() as i8;
    let mut bit_depth =
        (image.color().bits_per_pixel() / image.color().channel_count() as u16) as usize;

    let height = image.height() as usize;
    let width = image.width() as usize;

    // Image to RGB8 if requested
    if encoding.img_to_rgb8 && image.color() != image::ColorType::Rgb8 {
        image = image::DynamicImage::ImageRgb8(convert_to_rgb8(image));
        bit_depth = 8;
        channels = 3;
        assert!((image.color().bits_per_pixel() / image.color().channel_count() as u16) == 8);
    }

    // Encode the image if needed
    let mut image_bytes: Vec<u8> = Vec::new();
    if encoding.encode_images {
        match encoding.encode_format {
            EncodeFormat::Jpeg => {
                // Use JPEG encoder with specified quality
                let mut cursor = Cursor::new(&mut image_bytes);
                let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(
                    &mut cursor,
                    encoding.jpeg_quality,
                );
                encoder
                    .encode(
                        image.as_bytes(),
                        image.width(),
                        image.height(),
                        image.color().into(),
                    )
                    .map_err(|e| {
                        image::ImageError::IoError(std::io::Error::other(e.to_string()))
                    })?;
            }
            EncodeFormat::Png => {
                // Pre-allocate buffer based on image size estimate
                image_bytes.reserve(width * height * channels as usize);

                // PNG encoding with optimized settings
                image::codecs::png::PngEncoder::new_with_quality(
                    &mut Cursor::new(&mut image_bytes),
                    image::codecs::png::CompressionType::Fast,
                    image::codecs::png::FilterType::Adaptive,
                )
                .write_image(
                    image.as_bytes(),
                    image.width(),
                    image.height(),
                    image.color().into(),
                )
                .map_err(std::io::Error::other)?;
            }
        }

        channels = -1; // Signal the fact that the image is encoded
    } else {
        image_bytes = image.into_bytes();
    }

    Ok(ImagePayload {
        data: Arc::new(image_bytes),
        original_height,
        original_width,
        height,
        width,
        channels,
        bit_depth,
        is_encoded: encoding.encode_images,
    })
}

// ------------------------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use image::DynamicImage;
    use image::GenericImageView;

    #[tokio::test]
    async fn test_aspect_ratio_transform() {
        let config = ImageTransformConfig {
            crop_and_resize: true,
            default_image_size: 224,
            downsampling_ratio: 16,
            min_aspect_ratio: 0.5,
            max_aspect_ratio: 2.0,
            pre_encode_images: false,
            image_to_rgb8: false,
            encode_format: EncodeFormat::default(),
            jpeg_quality: DEFAULT_JPEG_QUALITY,
            pyramidal_rescale: None,
        };

        let transform = config.get_ar_aware_transform();

        // Test getting closest aspect ratio
        assert_eq!(transform.get_closest_aspect_ratio(100, 100), "1.000");
        assert_eq!(transform.get_closest_aspect_ratio(200, 100), "1.900");
        assert_eq!(transform.get_closest_aspect_ratio(100, 200), "0.526");

        // Test image resizing
        let img = DynamicImage::new_rgb8(300, 200);
        let resized = transform
            .crop_and_resize(&img, Some(&"1.000".to_string()))
            .await;
        assert_eq!(resized.dimensions(), (224, 224));

        let resized = transform
            .crop_and_resize(&img, Some(&"1.900".to_string()))
            .await;
        assert_eq!(resized.dimensions(), (304, 160));

        // Test empty aspect ratio input (should use closest)
        let img = DynamicImage::new_rgb8(400, 200);
        let resized = transform.crop_and_resize(&img, None).await;
        assert_eq!(resized.dimensions(), (304, 160));
    }

    #[test]
    fn test_build_image_size_list() {
        let sizes = build_image_size_list(224, 16, 0.5, 2.0);
        assert!(!sizes.is_empty());

        // Check all sizes respect min/max aspect ratio
        for (w, h) in sizes {
            let ar = w as f64 / h as f64;
            assert!((0.5..=2.0).contains(&ar));

            // Check dimensions are multiples of downsampling ratio
            assert_eq!(w % 16, 0);
            assert_eq!(h % 16, 0);
        }
    }

    #[tokio::test]
    async fn raw_payload_reuses_decoded_allocation_and_clones_share_pixels() {
        let image = DynamicImage::new_rgb8(16, 16);
        let pixels = image.as_bytes().as_ptr();
        let payload = image_to_payload(image, &None, &String::new(), ImageEncoding::default())
            .await
            .unwrap();

        assert_eq!(payload.data.as_ptr(), pixels);
        let cloned = payload.clone();
        assert!(Arc::ptr_eq(&payload.data, &cloned.data));
    }

    #[tokio::test]
    async fn test_image_to_payload_basic() {
        let img = DynamicImage::new_rgb8(100, 50);
        let result = image_to_payload(
            img.clone(),
            &None,
            &"".to_string(),
            ImageEncoding::default(),
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.width, 100);
        assert_eq!(payload.height, 50);
        assert_eq!(payload.original_width, 100);
        assert_eq!(payload.original_height, 50);
        assert_eq!(payload.channels, 3);
        assert_eq!(payload.bit_depth, 8);
        assert!(!payload.data.is_empty());
        assert!(!payload.is_encoded); // Should not be encoded
    }

    #[tokio::test]
    async fn test_image_to_payload_encoded() {
        let img = DynamicImage::new_rgb8(100, 50);
        let result = image_to_payload(
            img.clone(),
            &None,
            &"".to_string(),
            ImageEncoding {
                encode_images: true,
                ..Default::default()
            },
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.width, 100);
        assert_eq!(payload.height, 50);
        assert_eq!(payload.channels, -1); // Encoded images have channels = -1
        assert!(!payload.data.is_empty());
        assert!(payload.is_encoded); // Should be encoded

        // Should be able to decode the image back
        let decoded = image::load_from_memory(&payload.data);
        assert!(decoded.is_ok());
        let decoded_img = decoded.unwrap();
        assert_eq!(decoded_img.width(), 100);
        assert_eq!(decoded_img.height(), 50);
    }

    #[tokio::test]
    async fn test_image_to_payload_rgb8_conversion() {
        let img = DynamicImage::new_rgba8(100, 50); // RGBA image
        let result = image_to_payload(
            img.clone(),
            &None,
            &"".to_string(),
            ImageEncoding {
                img_to_rgb8: true,
                ..Default::default()
            },
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.channels, 3); // Should be converted to RGB
        assert_eq!(payload.bit_depth, 8);
    }

    #[tokio::test]
    async fn test_image_to_payload_with_transform() {
        let img = DynamicImage::new_rgb8(300, 200);
        let config = ImageTransformConfig {
            crop_and_resize: true,
            default_image_size: 224,
            downsampling_ratio: 16,
            min_aspect_ratio: 0.5,
            max_aspect_ratio: 2.0,
            pre_encode_images: false,
            image_to_rgb8: false,
            encode_format: EncodeFormat::default(),
            jpeg_quality: DEFAULT_JPEG_QUALITY,
            pyramidal_rescale: None,
        };
        let transform = Some(config.get_ar_aware_transform());

        let result = image_to_payload(
            img.clone(),
            &transform,
            &"".to_string(), // Empty string means auto-detect aspect ratio
            ImageEncoding::default(),
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.original_width, 300);
        assert_eq!(payload.original_height, 200);
        // Transformed size should be different
        assert_ne!(payload.width, 300);
        assert_ne!(payload.height, 200);
    }

    #[test]
    fn test_aspect_ratio_to_str() {
        assert_eq!(aspect_ratio_to_str((100, 100)), "1.000");
        assert_eq!(aspect_ratio_to_str((200, 100)), "2.000");
        assert_eq!(aspect_ratio_to_str((100, 200)), "0.500");
        assert_eq!(aspect_ratio_to_str((150, 100)), "1.500");
    }

    #[test]
    fn test_image_transform_config_defaults() {
        let config_json = r#"{
            "crop_and_resize": true,
            "default_image_size": 512,
            "downsampling_ratio": 16,
            "min_aspect_ratio": 0.75,
            "max_aspect_ratio": 1.33
        }"#;

        let config: ImageTransformConfig = serde_json::from_str(config_json).unwrap();
        assert!(config.crop_and_resize);
        assert_eq!(config.default_image_size, 512);
        assert_eq!(config.downsampling_ratio, 16);
        assert_eq!(config.min_aspect_ratio, 0.75);
        assert_eq!(config.max_aspect_ratio, 1.33);
        assert!(!config.pre_encode_images); // default
        assert!(!config.image_to_rgb8); // default
    }

    #[test]
    fn test_image_transform_config_full() {
        let config_json = r#"{
            "crop_and_resize": true,
            "default_image_size": 256,
            "downsampling_ratio": 8,
            "min_aspect_ratio": 0.5,
            "max_aspect_ratio": 2.0,
            "pre_encode_images": true,
            "image_to_rgb8": true
        }"#;

        let config: ImageTransformConfig = serde_json::from_str(config_json).unwrap();
        assert!(config.crop_and_resize);
        assert_eq!(config.default_image_size, 256);
        assert_eq!(config.downsampling_ratio, 8);
        assert_eq!(config.min_aspect_ratio, 0.5);
        assert_eq!(config.max_aspect_ratio, 2.0);
        assert!(config.pre_encode_images);
        assert!(config.image_to_rgb8);
    }

    #[test]
    fn test_ar_aware_transform_creation() {
        let config = ImageTransformConfig {
            crop_and_resize: true,
            default_image_size: 224,
            downsampling_ratio: 16,
            min_aspect_ratio: 0.5,
            max_aspect_ratio: 2.0,
            pre_encode_images: false,
            image_to_rgb8: false,
            encode_format: EncodeFormat::default(),
            jpeg_quality: DEFAULT_JPEG_QUALITY,
            pyramidal_rescale: None,
        };

        let transform = config.get_ar_aware_transform();

        // Should have aspect ratios within the specified range
        assert!(!transform.aspect_ratios.is_empty());
        for (ar, _) in &transform.aspect_ratios {
            assert!(*ar >= 0.5);
            assert!(*ar <= 2.0);
        }

        // Aspect ratios should be sorted
        for i in 1..transform.aspect_ratios.len() {
            assert!(transform.aspect_ratios[i - 1].0 <= transform.aspect_ratios[i].0);
        }
    }

    #[test]
    fn test_closest_aspect_ratio_exact_match() {
        let config = ImageTransformConfig {
            crop_and_resize: true,
            default_image_size: 224,
            downsampling_ratio: 16,
            min_aspect_ratio: 0.5,
            max_aspect_ratio: 2.0,
            pre_encode_images: false,
            image_to_rgb8: false,
            encode_format: EncodeFormat::default(),
            jpeg_quality: DEFAULT_JPEG_QUALITY,
            pyramidal_rescale: None,
        };
        let transform = config.get_ar_aware_transform();

        // Test with square image (aspect ratio = 1.0)
        let closest = transform.get_closest_aspect_ratio(100, 100);
        assert_eq!(closest, "1.000");
    }

    #[test]
    fn test_closest_aspect_ratio_edge_cases() {
        let config = ImageTransformConfig {
            crop_and_resize: true,
            default_image_size: 224,
            downsampling_ratio: 16,
            min_aspect_ratio: 0.5,
            max_aspect_ratio: 2.0,
            pre_encode_images: false,
            image_to_rgb8: false,
            encode_format: EncodeFormat::default(),
            jpeg_quality: DEFAULT_JPEG_QUALITY,
            pyramidal_rescale: None,
        };
        let transform = config.get_ar_aware_transform();

        // Test with very wide image (should clamp to max aspect ratio)
        let closest = transform.get_closest_aspect_ratio(1000, 100);
        let ar: f64 = closest.parse().unwrap();
        assert!(ar <= 2.0);

        // Test with very tall image (should clamp to min aspect ratio)
        let closest = transform.get_closest_aspect_ratio(100, 1000);
        let ar: f64 = closest.parse().unwrap();
        assert!(ar >= 0.5);
    }

    #[test]
    fn test_build_image_size_list_square() {
        let sizes = build_image_size_list(256, 16, 1.0, 1.0); // Only square aspect ratio
        assert!(!sizes.is_empty());

        for (w, h) in &sizes {
            assert_eq!(w, h); // All should be square
            assert_eq!(w % 16, 0); // Multiple of downsampling ratio
            assert_eq!(h % 16, 0);
        }
    }

    #[test]
    fn test_build_image_size_list_wide_range() {
        let sizes = build_image_size_list(512, 32, 0.25, 4.0); // Very wide range
        assert!(!sizes.is_empty());

        let mut min_ar = f64::INFINITY;
        let mut max_ar = 0.0f64;

        for (w, h) in &sizes {
            let ar = *w as f64 / *h as f64;
            min_ar = min_ar.min(ar);
            max_ar = max_ar.max(ar);

            assert_eq!(w % 32, 0);
            assert_eq!(h % 32, 0);
        }

        // Should cover the requested range
        assert!(min_ar <= 0.3); // Allow some tolerance
        assert!(max_ar >= 3.5);
    }

    #[tokio::test]
    async fn test_crop_and_resize_no_change_needed() {
        let config = ImageTransformConfig {
            crop_and_resize: true,
            default_image_size: 224,
            downsampling_ratio: 16,
            min_aspect_ratio: 0.5,
            max_aspect_ratio: 2.0,
            pre_encode_images: false,
            image_to_rgb8: false,
            encode_format: EncodeFormat::default(),
            jpeg_quality: DEFAULT_JPEG_QUALITY,
            pyramidal_rescale: None,
        };
        let transform = config.get_ar_aware_transform();

        // Create an image that already has the target size
        let img = DynamicImage::new_rgb8(224, 224);
        let result = transform
            .crop_and_resize(&img, Some(&"1.000".to_string()))
            .await;

        // Should return the same image since no resize is needed
        assert_eq!(result.width(), 224);
        assert_eq!(result.height(), 224);
    }

    #[tokio::test]
    async fn standard_rgba16_resize_ignores_hidden_color() {
        let config: ImageTransformConfig = serde_json::from_str(
            r#"{
            "crop_and_resize":true,"default_image_size":2,"downsampling_ratio":1,
            "min_aspect_ratio":1,"max_aspect_ratio":1
        }"#,
        )
        .unwrap();
        let image = DynamicImage::ImageRgba16(image::ImageBuffer::from_fn(6, 4, |x, _| {
            if x % 2 == 0 {
                image::Rgba([65535, 0, 0, 0])
            } else {
                image::Rgba([0, 65535, 0, 65535])
            }
        }));
        let output = config
            .get_ar_aware_transform()
            .crop_and_resize(&image, None)
            .await;
        assert_eq!(output.dimensions(), (2, 2));
        for pixel in output.as_rgba16().unwrap().pixels() {
            assert_eq!(pixel[0], 0);
            assert!(pixel[1] > 65000);
            assert!((1..65535).contains(&pixel[3]));
        }
    }

    #[test]
    fn test_image_to_dyn_image_rgb() {
        let width = 10;
        let height = 10;
        let mut img = Image::new(width, height, fr::PixelType::U8x3);

        // Fill with some test data
        let buffer = img.buffer_mut();
        for (i, item) in buffer.iter_mut().enumerate() {
            *item = (i % 256) as u8;
        }

        let dyn_img = image_to_dyn_image(img);
        assert_eq!(dyn_img.width(), width);
        assert_eq!(dyn_img.height(), height);
        assert_eq!(dyn_img.color(), image::ColorType::Rgb8);
    }

    #[test]
    fn test_image_to_dyn_image_rgba() {
        let width = 5;
        let height = 5;
        let mut img = Image::new(width, height, fr::PixelType::U8x4);

        let buffer = img.buffer_mut();
        for (i, item) in buffer.iter_mut().enumerate() {
            *item = ((i * 63) % 256) as u8;
        }

        let dyn_img = image_to_dyn_image(img);
        assert_eq!(dyn_img.width(), width);
        assert_eq!(dyn_img.height(), height);
        assert_eq!(dyn_img.color(), image::ColorType::Rgba8);
    }

    #[test]
    fn test_image_to_dyn_image_grayscale() {
        let width = 8;
        let height = 8;
        let mut img = Image::new(width, height, fr::PixelType::U8);

        let buffer = img.buffer_mut();
        for (i, item) in buffer.iter_mut().enumerate() {
            *item = (i % 256) as u8;
        }

        let dyn_img = image_to_dyn_image(img);
        assert_eq!(dyn_img.width(), width);
        assert_eq!(dyn_img.height(), height);
        assert_eq!(dyn_img.color(), image::ColorType::L8);
    }

    #[test]
    fn test_image_to_dyn_image_u16() {
        let mut img = Image::new(2, 2, fr::PixelType::U16x4);
        let values: Vec<u16> = (0u16..16).map(|i| i * 1000).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        img.buffer_mut().copy_from_slice(&bytes);

        let dyn_img = image_to_dyn_image(img);
        assert_eq!(dyn_img.color(), image::ColorType::Rgba16);
        assert_eq!(dyn_img.as_rgba16().unwrap().as_raw(), &values);
    }

    #[test]
    #[should_panic(expected = "Unsupported pixel type")]
    fn test_image_to_dyn_image_unsupported() {
        let img = Image::new(1, 1, fr::PixelType::I32);
        image_to_dyn_image(img);
    }

    #[test]
    fn test_convert_to_rgb8_rgba_compositing() {
        // Create a 3x1 RGBA image with different alpha values
        let mut rgba_img = image::RgbaImage::new(3, 1);
        rgba_img.put_pixel(0, 0, image::Rgba([255u8, 100u8, 50u8, 255u8])); // Fully opaque
        rgba_img.put_pixel(1, 0, image::Rgba([200u8, 100u8, 50u8, 128u8])); // Semi-transparent
        rgba_img.put_pixel(2, 0, image::Rgba([255u8, 0u8, 0u8, 0u8])); // Fully transparent

        let dyn_img = image::DynamicImage::ImageRgba8(rgba_img);
        let rgb_img = convert_to_rgb8(dyn_img);

        assert_eq!(rgb_img.dimensions(), (3, 1));

        // Pixel 0: Fully opaque - should preserve RGB values
        let pixel0 = rgb_img.get_pixel(0, 0);
        assert_eq!(pixel0[0], 255, "Pixel 0 R");
        assert_eq!(pixel0[1], 100, "Pixel 0 G");
        assert_eq!(pixel0[2], 50, "Pixel 0 B");

        // Pixel 1: Semi-transparent - should be composited with gray background
        let pixel1 = rgb_img.get_pixel(1, 0);
        assert!(
            (pixel1[0] as i32 - 164).abs() <= 2,
            "Pixel 1 R mismatch: {}",
            pixel1[0]
        );
        assert!(
            (pixel1[1] as i32 - 114).abs() <= 2,
            "Pixel 1 G mismatch: {}",
            pixel1[1]
        );
        assert!(
            (pixel1[2] as i32 - 89).abs() <= 2,
            "Pixel 1 B mismatch: {}",
            pixel1[2]
        );

        // Pixel 2: Fully transparent - should result in gray background
        let pixel2 = rgb_img.get_pixel(2, 0);
        assert_eq!(pixel2[0], 128, "Pixel 2 R");
        assert_eq!(pixel2[1], 128, "Pixel 2 G");
        assert_eq!(pixel2[2], 128, "Pixel 2 B");
    }

    #[test]
    fn test_convert_to_rgb8_grayscale() {
        // Create a grayscale image
        let mut gray_img = image::GrayImage::new(1, 1);
        gray_img.put_pixel(0, 0, image::Luma([100u8]));

        let dyn_img = image::DynamicImage::ImageLuma8(gray_img);
        let rgb_img = convert_to_rgb8(dyn_img);

        // Grayscale should convert to RGB with same value across channels
        let pixel = rgb_img.get_pixel(0, 0);
        assert_eq!(pixel[0], 100);
        assert_eq!(pixel[1], 100);
        assert_eq!(pixel[2], 100);
    }

    #[test]
    fn test_convert_to_rgb8_rgb_passthrough() {
        // Create an RGB image
        let mut rgb_img = image::RgbImage::new(1, 1);
        rgb_img.put_pixel(0, 0, image::Rgb([255u8, 100u8, 50u8]));

        let dyn_img = image::DynamicImage::ImageRgb8(rgb_img);
        let result = convert_to_rgb8(dyn_img);

        // RGB should pass through unchanged
        let pixel = result.get_pixel(0, 0);
        assert_eq!(pixel[0], 255);
        assert_eq!(pixel[1], 100);
        assert_eq!(pixel[2], 50);
    }

    #[test]
    fn test_convert_to_rgb8_all_alpha_formats_composite_on_gray() {
        let cases: Vec<(&str, image::DynamicImage)> = vec![
            (
                "La8",
                image::DynamicImage::ImageLumaA8(image::ImageBuffer::from_fn(2, 1, |x, _| {
                    if x == 0 {
                        image::LumaA([200u8, 255])
                    } else {
                        image::LumaA([0u8, 0])
                    }
                })),
            ),
            (
                "La16",
                image::DynamicImage::ImageLumaA16(image::ImageBuffer::from_fn(2, 1, |x, _| {
                    if x == 0 {
                        image::LumaA([200u16 * 257, u16::MAX])
                    } else {
                        image::LumaA([0u16, 0])
                    }
                })),
            ),
            (
                "Rgba16",
                image::DynamicImage::ImageRgba16(image::ImageBuffer::from_fn(2, 1, |x, _| {
                    if x == 0 {
                        image::Rgba([200u16 * 257, 200u16 * 257, 200u16 * 257, u16::MAX])
                    } else {
                        image::Rgba([u16::MAX, 0, 0, 0])
                    }
                })),
            ),
            (
                "Rgba32F",
                image::DynamicImage::ImageRgba32F(image::ImageBuffer::from_fn(2, 1, |x, _| {
                    if x == 0 {
                        image::Rgba([200.0 / 255.0, 200.0 / 255.0, 200.0 / 255.0, 1.0])
                    } else {
                        image::Rgba([1.0, 0.0, 0.0, 0.0])
                    }
                })),
            ),
        ];

        for (name, img) in cases {
            let rgb = convert_to_rgb8(img);
            assert_eq!(
                *rgb.get_pixel(0, 0),
                image::Rgb([200, 200, 200]),
                "{name} opaque"
            );
            assert_eq!(
                *rgb.get_pixel(1, 0),
                image::Rgb([128, 128, 128]),
                "{name} transparent"
            );
        }
    }

    #[tokio::test]
    async fn test_image_encoding_check_color_matches_encoders() {
        let images = vec![
            image::DynamicImage::ImageLuma8(image::GrayImage::new(2, 2)),
            image::DynamicImage::ImageLumaA8(image::GrayAlphaImage::new(2, 2)),
            image::DynamicImage::ImageRgb8(image::RgbImage::new(2, 2)),
            image::DynamicImage::ImageRgba8(image::RgbaImage::new(2, 2)),
            image::DynamicImage::ImageLuma16(image::ImageBuffer::new(2, 2)),
            image::DynamicImage::ImageLumaA16(image::ImageBuffer::new(2, 2)),
            image::DynamicImage::ImageRgb16(image::ImageBuffer::new(2, 2)),
            image::DynamicImage::ImageRgba16(image::ImageBuffer::new(2, 2)),
            image::DynamicImage::ImageRgb32F(image::ImageBuffer::new(2, 2)),
            image::DynamicImage::ImageRgba32F(image::ImageBuffer::new(2, 2)),
        ];

        for encode_format in [EncodeFormat::Png, EncodeFormat::Jpeg] {
            for img_to_rgb8 in [false, true] {
                let encoding = ImageEncoding {
                    encode_images: true,
                    img_to_rgb8,
                    encode_format,
                    jpeg_quality: 80,
                };
                for img in &images {
                    let color = img.color();
                    let checked = encoding.check_color(color).is_ok();
                    let actual = image_to_payload(img.clone(), &None, &String::new(), encoding)
                        .await
                        .is_ok();
                    assert_eq!(
                        checked, actual,
                        "mismatch for {encode_format:?} img_to_rgb8={img_to_rgb8} color={color:?}"
                    );
                }
            }
        }
    }
}
