use crate::image_processing;
use crate::structs::{to_python_image_payload, ImagePayload, Sample};
use log::{debug, error};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn decode_path(path: &Path) -> image::ImageResult<image::DynamicImage> {
    let file = std::fs::File::open(path)
        .map_err(|error| image::ImageError::IoError(std::io::Error::other(error)))?;
    let reader = std::io::BufReader::new(file);
    image_processing::decode_image(|| {
        image::ImageReader::new(reader)
            .with_guessed_format()?
            .decode()
    })
}

async fn image_from_path(path: &Path) -> Result<image::DynamicImage, image::ImageError> {
    let path = path.to_owned();
    let result = tokio::task::spawn_blocking(move || decode_path(&path)).await;
    match result {
        Ok(result) => result,
        // Decoding panics are contained above; unexpected task panics remain fatal.
        Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
        Err(error) => Err(image::ImageError::IoError(std::io::Error::other(error))),
    }
}

async fn image_payload_from_path(
    path: &Path,
    img_tfm: &Option<image_processing::ARAwareTransform>,
    encoding: image_processing::ImageEncoding,
) -> Result<ImagePayload, image::ImageError> {
    to_payload(image_from_path(path).await, img_tfm, encoding).await
}

async fn to_payload(
    decoded: image::ImageResult<image::DynamicImage>,
    transform: &Option<image_processing::ARAwareTransform>,
    encoding: image_processing::ImageEncoding,
) -> image::ImageResult<ImagePayload> {
    image_processing::image_to_payload(decoded?, transform, &String::new(), encoding).await
}

pub(crate) async fn load_on_worker(
    path: &Path,
    transform: &Option<image_processing::ARAwareTransform>,
    encoding: image_processing::ImageEncoding,
) -> Result<Sample, ()> {
    debug!("Starting to process file: {}", path.display());
    into_sample(
        path,
        to_payload(decode_path(path), transform, encoding).await,
    )
}

pub(crate) async fn pull_sample(
    path: PathBuf,
    img_tfm: Arc<Option<image_processing::ARAwareTransform>>,
    encoding: image_processing::ImageEncoding,
) -> Result<Sample, ()> {
    debug!("Starting to process file: {}", path.display());
    into_sample(
        &path,
        image_payload_from_path(&path, &img_tfm, encoding).await,
    )
}

fn into_sample(path: &Path, image: image::ImageResult<ImagePayload>) -> Result<Sample, ()> {
    let image = image
        .map_err(|error| error!("Failed to load image from path {}: {error}", path.display()))?;
    Ok(Sample {
        array: None,
        id: path.to_string_lossy().into_owned(),
        source: "filesystem".to_string(),
        image: to_python_image_payload(image),
        attributes: HashMap::new(),
        coca_embedding: vec![],
        tags: vec![],
        masks: HashMap::new(),
        latents: HashMap::new(),
        additional_images: HashMap::new(),
        duplicate_state: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_processing::ImageTransformConfig;
    use std::fs;
    use tempfile::TempDir;

    fn create_test_image(path: &std::path::Path) {
        // Create a simple 1x1 PNG image
        let img = image::DynamicImage::new_rgb8(1, 1);
        img.save(path).unwrap();
    }

    #[tokio::test]
    async fn decoder_panic_is_a_bad_image_and_later_images_still_decode() {
        let task = tokio::spawn(async {
            let error = tokio::task::spawn_blocking(|| {
                image_processing::decode_image::<image::DynamicImage>(|| {
                    panic!("injected decoder panic")
                })
            })
            .await
            .unwrap()
            .unwrap_err();
            assert!(error
                .to_string()
                .contains("decoder panicked: injected decoder panic"));

            let directory = TempDir::new().unwrap();
            let path = directory.path().join("good.png");
            create_test_image(&path);
            image_from_path(&path).await.unwrap()
        });
        // A decoder panic must not escape as a JoinError on the sample task.
        let image = task.await.unwrap();
        assert_eq!((image.width(), image.height()), (1, 1));
    }

    #[tokio::test]
    async fn test_image_from_path_success() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test.png");
        create_test_image(&image_path);

        let result = image_from_path(&image_path).await;
        assert!(result.is_ok());

        let img = result.unwrap();
        assert_eq!(img.width(), 1);
        assert_eq!(img.height(), 1);
    }

    #[tokio::test]
    async fn test_image_from_path_invalid_file() {
        let result = image_from_path(Path::new("/nonexistent/path.png")).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_image_from_path_invalid_image_data() {
        let temp_dir = TempDir::new().unwrap();
        let file_path = temp_dir.path().join("not_an_image.txt");
        fs::write(&file_path, "This is not image data").unwrap();

        let result = image_from_path(&file_path).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_image_payload_from_path_basic() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test.png");
        create_test_image(&image_path);

        let result = image_payload_from_path(
            &image_path,
            &None,
            image_processing::ImageEncoding::default(),
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.width, 1);
        assert_eq!(payload.height, 1);
        assert_eq!(payload.original_width, 1);
        assert_eq!(payload.original_height, 1);
        assert!(!payload.data.is_empty());
    }

    #[tokio::test]
    async fn test_image_payload_from_path_with_transform() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test.png");

        // Create a larger test image
        let img = image::DynamicImage::new_rgb8(100, 100);
        img.save(&image_path).unwrap();

        let transform_config = ImageTransformConfig {
            crop_and_resize: true,
            default_image_size: 64,
            downsampling_ratio: 16,
            min_aspect_ratio: 0.5,
            max_aspect_ratio: 2.0,
            pre_encode_images: false,
            image_to_rgb8: false,
            encode_format: image_processing::EncodeFormat::default(),
            jpeg_quality: 92,
        };

        let transform = Some(transform_config.get_ar_aware_transform());

        let result = image_payload_from_path(
            &image_path,
            &transform,
            image_processing::ImageEncoding::default(),
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.original_width, 100);
        assert_eq!(payload.original_height, 100);
        // Transformed size should be different
        assert_ne!(payload.width, 100);
        assert_ne!(payload.height, 100);
    }

    #[tokio::test]
    async fn test_image_payload_from_path_with_encoding() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test.png");
        create_test_image(&image_path);

        let result = image_payload_from_path(
            &image_path,
            &None,
            image_processing::ImageEncoding {
                encode_images: true,
                ..Default::default()
            },
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.channels, -1); // Encoded images have channels = -1
        assert!(!payload.data.is_empty());

        // Should be able to decode the image
        let decoded = image::load_from_memory(&payload.data);
        assert!(decoded.is_ok());
    }

    #[tokio::test]
    async fn test_image_payload_from_path_rgb8_conversion() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test.png");

        // Create an RGBA image
        let img = image::DynamicImage::new_rgba8(1, 1);
        img.save(&image_path).unwrap();

        let result = image_payload_from_path(
            &image_path,
            &None,
            image_processing::ImageEncoding {
                img_to_rgb8: true,
                ..Default::default()
            },
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.channels, 3); // Should be converted to RGB (3 channels)
        assert_eq!(payload.bit_depth, 8);
    }

    #[tokio::test]
    async fn test_rgba_to_rgb8_compositing() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test_rgba_composite.png");

        // Create a 3x1 RGBA image with three different alpha values
        let mut img = image::RgbaImage::new(3, 1);
        img.put_pixel(0, 0, image::Rgba([255u8, 100u8, 50u8, 255u8])); // Fully opaque
        img.put_pixel(1, 0, image::Rgba([200u8, 100u8, 50u8, 128u8])); // Semi-transparent (50%)
        img.put_pixel(2, 0, image::Rgba([255u8, 0u8, 0u8, 0u8])); // Fully transparent
        let dyn_img = image::DynamicImage::ImageRgba8(img);
        dyn_img.save(&image_path).unwrap();

        let result = image_payload_from_path(
            &image_path,
            &None,
            image_processing::ImageEncoding {
                img_to_rgb8: true,
                ..Default::default()
            },
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.channels, 3);
        assert_eq!(payload.bit_depth, 8);
        assert_eq!(payload.width, 3);
        assert_eq!(payload.height, 1);

        // Pixel 0: Fully opaque - should preserve RGB values
        assert_eq!(payload.data[0], 255, "Pixel 0 R");
        assert_eq!(payload.data[1], 100, "Pixel 0 G");
        assert_eq!(payload.data[2], 50, "Pixel 0 B");

        // Pixel 1: Semi-transparent - should be composited with gray background
        // With alpha=128/255 ≈ 0.502, we expect roughly:
        // R: 200 * 0.502 + 128 * 0.498 ≈ 164
        // G: 100 * 0.502 + 128 * 0.498 ≈ 114
        // B: 50 * 0.502 + 128 * 0.498 ≈ 89
        assert!(
            (payload.data[3] as i32 - 164).abs() <= 2,
            "Pixel 1 R mismatch: {}",
            payload.data[3]
        );
        assert!(
            (payload.data[4] as i32 - 114).abs() <= 2,
            "Pixel 1 G mismatch: {}",
            payload.data[4]
        );
        assert!(
            (payload.data[5] as i32 - 89).abs() <= 2,
            "Pixel 1 B mismatch: {}",
            payload.data[5]
        );

        // Pixel 2: Fully transparent - should result in gray background (128, 128, 128)
        assert_eq!(payload.data[6], 128, "Pixel 2 R");
        assert_eq!(payload.data[7], 128, "Pixel 2 G");
        assert_eq!(payload.data[8], 128, "Pixel 2 B");
    }

    #[tokio::test]
    async fn test_grayscale_to_rgb8_default_conversion() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test_gray.png");

        // Create a grayscale image
        let mut img = image::GrayImage::new(1, 1);
        img.put_pixel(0, 0, image::Luma([100u8]));
        let dyn_img = image::DynamicImage::ImageLuma8(img);
        dyn_img.save(&image_path).unwrap();

        let result = image_payload_from_path(
            &image_path,
            &None,
            image_processing::ImageEncoding {
                img_to_rgb8: true,
                ..Default::default()
            },
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.channels, 3);

        // Grayscale should convert to RGB with same value across channels
        assert_eq!(payload.data[0], 100);
        assert_eq!(payload.data[1], 100);
        assert_eq!(payload.data[2], 100);
    }

    #[tokio::test]
    async fn test_rgb_to_rgb8_passthrough() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test_rgb.png");

        // Create an RGB image
        let mut img = image::RgbImage::new(1, 1);
        img.put_pixel(0, 0, image::Rgb([255u8, 100u8, 50u8]));
        let dyn_img = image::DynamicImage::ImageRgb8(img);
        dyn_img.save(&image_path).unwrap();

        let result = image_payload_from_path(
            &image_path,
            &None,
            image_processing::ImageEncoding {
                img_to_rgb8: true,
                ..Default::default()
            },
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.channels, 3);

        // RGB should pass through unchanged
        assert_eq!(payload.data[0], 255);
        assert_eq!(payload.data[1], 100);
        assert_eq!(payload.data[2], 50);
    }

    #[tokio::test]
    async fn test_pull_sample_success() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test.png");
        create_test_image(&image_path);

        let result = pull_sample(
            image_path.clone(),
            Arc::new(None),
            image_processing::ImageEncoding::default(),
        )
        .await;

        assert!(result.is_ok());

        let sample = result.unwrap();
        assert_eq!(sample.source, "filesystem");
        assert_eq!(sample.id, image_path.to_str().unwrap());
        let payload = sample.image.get_payload();
        assert_eq!(payload.width, 1);
        assert_eq!(payload.height, 1);
        assert!(sample.attributes.is_empty());
        assert!(sample.coca_embedding.is_empty());
        assert!(sample.tags.is_empty());
        assert!(sample.masks.is_empty());
        assert!(sample.latents.is_empty());
        assert!(sample.additional_images.is_empty());
        assert_eq!(sample.duplicate_state, 0);
    }

    #[tokio::test]
    async fn test_pull_sample_invalid_path() {
        let result = pull_sample(
            "/nonexistent/path.png".into(),
            Arc::new(None),
            image_processing::ImageEncoding::default(),
        )
        .await;

        assert!(result.is_err());
    }

    fn create_test_webp_image(path: &std::path::Path) {
        // Create a simple 2x2 WebP image
        let img = image::DynamicImage::new_rgb8(2, 2);
        img.save_with_format(path, image::ImageFormat::WebP)
            .unwrap();
    }

    fn create_test_jpeg_image(path: &std::path::Path) {
        // Create a simple 3x3 JPEG image
        let img = image::DynamicImage::new_rgb8(3, 3);
        img.save_with_format(path, image::ImageFormat::Jpeg)
            .unwrap();
    }

    #[tokio::test]
    async fn test_image_from_path_jpeg() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test.jpg");
        create_test_jpeg_image(&image_path);

        let result = image_from_path(&image_path).await;
        if let Err(e) = &result {
            eprintln!("Error loading JPEG: {}", e);
        }
        assert!(result.is_ok(), "Failed to load JPEG image");

        let img = result.unwrap();
        assert_eq!(img.width(), 3);
        assert_eq!(img.height(), 3);
    }

    #[tokio::test]
    async fn test_image_from_path_webp() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test.webp");
        create_test_webp_image(&image_path);

        let result = image_from_path(&image_path).await;
        assert!(result.is_ok());

        let img = result.unwrap();
        assert_eq!(img.width(), 2);
        assert_eq!(img.height(), 2);
    }

    #[tokio::test]
    async fn test_image_payload_from_path_jpeg() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test.jpg");
        create_test_jpeg_image(&image_path);

        let result = image_payload_from_path(
            &image_path,
            &None,
            image_processing::ImageEncoding::default(),
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.width, 3);
        assert_eq!(payload.height, 3);
        assert_eq!(payload.original_width, 3);
        assert_eq!(payload.original_height, 3);
        assert!(!payload.data.is_empty());
    }

    #[tokio::test]
    async fn test_image_payload_from_path_webp() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test.webp");
        create_test_webp_image(&image_path);

        let result = image_payload_from_path(
            &image_path,
            &None,
            image_processing::ImageEncoding::default(),
        )
        .await;

        assert!(result.is_ok());
        let payload = result.unwrap();
        assert_eq!(payload.width, 2);
        assert_eq!(payload.height, 2);
        assert_eq!(payload.original_width, 2);
        assert_eq!(payload.original_height, 2);
        assert!(!payload.data.is_empty());
    }

    #[tokio::test]
    async fn test_pull_sample_webp() {
        let temp_dir = TempDir::new().unwrap();
        let image_path = temp_dir.path().join("test.webp");
        create_test_webp_image(&image_path);

        let result = pull_sample(
            image_path.clone(),
            Arc::new(None),
            image_processing::ImageEncoding::default(),
        )
        .await;

        assert!(result.is_ok());

        let sample = result.unwrap();
        assert_eq!(sample.source, "filesystem");
        assert_eq!(sample.id, image_path.to_str().unwrap());
        let payload = sample.image.get_payload();
        assert_eq!(payload.width, 2);
        assert_eq!(payload.height, 2);
    }
}
