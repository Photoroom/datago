use crate::disk_cache::DiskCache;
use crate::image_processing;
use crate::structs::{
    to_python_image_payload, to_python_image_payload_map, CocaEmbedding, ImagePayload,
    LatentPayload, Sample, SharedClient, UrlLatent,
};
use bytes::Bytes;
use log::{error, warn};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
// ------------------------------------------------------------------
#[derive(Debug, Serialize, Deserialize)]
struct SampleMetadata {
    id: String,
    source: String,
    attributes: HashMap<String, serde_json::Value>,
    duplicate_state: Option<i32>,
    image_direct_url: Option<String>,
    latents: Option<Vec<UrlLatent>>,
    tags: Option<Vec<String>>,
    coca_embedding: Option<CocaEmbedding>,
}

pub async fn bytes_from_url(
    shared_client: &SharedClient,
    url: &str,
    auth_token: Option<&str>,
) -> Option<Vec<u8>> {
    download_bytes(shared_client, url, auth_token)
        .await
        .map(|(bytes, _)| bytes.to_vec())
}

async fn download_bytes(
    shared_client: &SharedClient,
    url: &str,
    auth_token: Option<&str>,
) -> Option<(Bytes, bool)> {
    // Retry on the request a few times
    let timeout = std::time::Duration::from_secs(120);
    let _permit = shared_client.semaphore.acquire().await.ok()?;

    // Get a client reference with optimized settings
    let client = &shared_client.client;

    // Send request with specific timeout and connection settings
    let mut request = client
        .get(url)
        .timeout(timeout)
        .header(reqwest::header::CONNECTION, "keep-alive");

    if let Some(token) = auth_token {
        request = request.header(reqwest::header::AUTHORIZATION, format!("Bearer {}", token));
    }

    let response = request.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    let complete = response.status() == reqwest::StatusCode::OK;
    response.bytes().await.ok().map(|bytes| (bytes, complete))
}

struct PayloadReader<'a> {
    http: &'a SharedClient,
    cache: Option<&'a Arc<DiskCache>>,
}

impl PayloadReader<'_> {
    async fn read<T>(
        &self,
        url: &str,
        retries: u8,
        decode: impl Fn(&[u8]) -> std::io::Result<T>,
    ) -> std::io::Result<T> {
        if let Some(cache) = self.cache {
            let cache = cache.clone();
            let key = url.to_owned();
            if let Some(bytes) = tokio::task::spawn_blocking(move || cache.get(&key))
                .await
                .ok()
                .flatten()
            {
                if let Ok(value) = decode(&bytes) {
                    return Ok(value);
                }
            }
        }
        for _ in 0..retries {
            if let Some((bytes, complete)) = download_bytes(self.http, url, None).await {
                match decode(&bytes) {
                    Ok(value) => {
                        if let Some(cache) = self.cache.filter(|_| complete) {
                            let cache = cache.clone();
                            let key = url.to_owned();
                            let _ = tokio::task::spawn_blocking(move || cache.insert(&key, bytes))
                                .await;
                        }
                        return Ok(value);
                    }
                    Err(error) => {
                        warn!("Failed to decode image from URL: {url}. Retrying: {error}")
                    }
                }
            }
        }
        Err(std::io::Error::other("Failed to fetch payload"))
    }
}

async fn image_payload_from_url(
    client: &PayloadReader<'_>,
    url: &str,
    img_tfm: &Option<image_processing::ARAwareTransform>,
    aspect_ratio: &String,
    retries: u8,
    encoding: image_processing::ImageEncoding,
) -> Result<ImagePayload, image::ImageError> {
    let image = client
        .read(url, retries, |bytes| {
            image_processing::decode_image(|| image::load_from_memory(bytes))
                .map_err(std::io::Error::other)
        })
        .await?;
    image_processing::image_to_payload(image, img_tfm, aspect_ratio, encoding).await
}

pub(crate) async fn pull_sample(
    http: &SharedClient,
    cache: Option<&Arc<DiskCache>>,
    sample_json: serde_json::Value,
    img_tfm: Arc<Option<image_processing::ARAwareTransform>>,
    retries: u8,
    encoding: image_processing::ImageEncoding,
) -> Result<Sample, ()> {
    let client = PayloadReader { http, cache };
    // Deserialize the sample metadata
    let sample: SampleMetadata = serde_json::from_value(sample_json).map_err(|error| {
        error!("Invalid sample metadata: {error}");
    })?;

    // Pull the image for a start, get an idea of the speed
    let mut image_payload: Option<ImagePayload> = None;
    let mut aspect_ratio = String::new();

    if let Some(image_url) = &sample.image_direct_url {
        image_payload = match image_payload_from_url(
            &client,
            image_url,
            &img_tfm,
            &String::new(),
            retries,
            encoding,
        )
        .await
        {
            Ok(payload) => {
                aspect_ratio = image_processing::aspect_ratio_to_str((
                    payload.width as u32,
                    payload.height as u32,
                ));
                Some(payload)
            }
            Err(e) => {
                error!("Failed to get image from URL: {image_url}\n {e:?}");
                error!("Error: {e:?}");
                return Err(());
            }
        };
    }

    // Same for the latents, mask and masked images, if they exist
    let mut masks: HashMap<String, ImagePayload> = HashMap::new();
    let mut additional_images: HashMap<String, ImagePayload> = HashMap::new();
    let mut latents: HashMap<String, LatentPayload> = HashMap::new();

    if let Some(exposed_latents) = &sample.latents {
        for latent in exposed_latents {
            if latent.latent_type.contains("image") && !latent.latent_type.contains("latent_") {
                // Image types, registered as latents but they need to be jpg-decoded
                match image_payload_from_url(
                    &client,
                    &latent.file_direct_url,
                    &img_tfm,
                    &aspect_ratio,
                    retries,
                    encoding,
                )
                .await
                {
                    Ok(additional_image_payload) => {
                        additional_images
                            .insert(latent.latent_type.clone(), additional_image_payload);
                    }

                    Err(e) => {
                        warn!(
                            "Failed to get additional image from URL: {} {} {:?}",
                            latent.latent_type, latent.file_direct_url, e
                        );
                        return Err(());
                    }
                }
            } else if latent.is_mask {
                // Mask types, registered as latents but they need to be png-decoded
                let mask_encoding = image_processing::ImageEncoding {
                    img_to_rgb8: false, // Masks are not converted to RGB8
                    encode_format: image_processing::EncodeFormat::Png, // Masks are always PNGs, never JPEGs
                    ..encoding
                };
                match image_payload_from_url(
                    &client,
                    &latent.file_direct_url,
                    &img_tfm,
                    &aspect_ratio,
                    retries,
                    mask_encoding,
                )
                .await
                {
                    Ok(mask_payload) => {
                        masks.insert(latent.latent_type.clone(), mask_payload);
                    }

                    Err(e) => {
                        warn!(
                            "Failed to get mask from URL: {} {} {:?}",
                            latent.latent_type, latent.file_direct_url, e
                        );
                        return Err(());
                    }
                }
            } else {
                // Vanilla latents, pure binary payloads
                match client
                    .read(&latent.file_direct_url, 5, |bytes| Ok(bytes.to_vec()))
                    .await
                {
                    Ok(latent_payload) => {
                        latents.insert(
                            latent.latent_type.clone(),
                            LatentPayload {
                                len: latent_payload.len(),
                                data: latent_payload,
                            },
                        );
                    }
                    Err(e) => {
                        error!("Error fetching latent: {} {}", latent.file_direct_url, e);
                        return Err(());
                    }
                }
            }
        }
    }

    // Add the images and latents to the sample
    let pulled_sample = Sample {
        array: None,
        id: sample.id,
        source: sample.source,
        attributes: sample.attributes,
        duplicate_state: sample.duplicate_state.unwrap_or(-1),
        image: to_python_image_payload(image_payload.unwrap_or_default()),
        masks: to_python_image_payload_map(masks),
        additional_images: to_python_image_payload_map(additional_images),
        latents,
        coca_embedding: sample.coca_embedding.unwrap_or_default().vector,
        tags: sample.tags.unwrap_or_default(),
    };

    Ok(pulled_sample)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structs::new_shared_client;
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use tokio::time::timeout;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn http_error_bodies_are_not_returned_as_payloads() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(404).set_body_string("not found"))
            .expect(1)
            .mount(&server)
            .await;
        let client = new_shared_client(1);
        assert!(bytes_from_url(&client, &server.uri(), None).await.is_none());
    }

    #[tokio::test]
    async fn closed_connection_pool_does_not_issue_requests() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_string("payload"))
            .expect(0)
            .mount(&server)
            .await;
        let client = new_shared_client(1);
        client.semaphore.close();
        assert!(bytes_from_url(&client, &server.uri(), None).await.is_none());
    }

    #[tokio::test]
    async fn test_semaphore_connection_limiting() {
        // Create a shared client with only 2 max connections
        let shared_client = Arc::new(new_shared_client(2));

        // Create a mock server that simulates a slow API response
        let server = MockServer::start().await;
        let _mock = Mock::given(method("GET"))
            .and(path("/test"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string("test response")
                    .set_delay(Duration::from_millis(100)),
            ) // Simulate 100ms runtime of the request
            .expect(3)
            .mount(&server)
            .await;

        let url = format!("{}/test", server.uri());

        // Track when each request starts and completes
        let mut handles = Vec::new();

        // Spawn 3 tasks to test limiting using the actual bytes_from_url function
        for i in 0..3 {
            let client = shared_client.clone();
            let url = url.clone();
            let handle = tokio::spawn(async move {
                let request_start = Instant::now();

                let result = bytes_from_url(&client, &url, None).await;
                let request_end = Instant::now();

                (i, result.is_some(), request_start, request_end)
            });
            handles.push(handle);
        }

        // Wait for all requests to complete with timeout
        let result = timeout(Duration::from_secs(5), async {
            let mut results = Vec::new();
            for handle in handles {
                if let Ok((i, success, req_start, req_end)) = handle.await {
                    results.push((i, success, req_start, req_end));
                }
            }
            results
        })
        .await;

        assert!(
            result.is_ok(),
            "Test timed out - semaphore may not be working correctly"
        );
        let results = result.unwrap();

        // All requests should succeed
        for (i, success, _, _) in &results {
            assert!(success, "Request {} failed", i);
        }

        // Verify we made the expected number of requests
        assert_eq!(results.len(), 3);

        // Sort results by completion time to analyze concurrency
        let mut sorted_results = results;
        sorted_results.sort_by_key(|result| result.3);

        // Calculate the timing to verify semaphore limiting
        let first_request_start = sorted_results[0].2;
        let first_request_end = sorted_results[0].3;
        let first_request_duration = first_request_end.duration_since(first_request_start);
        let second_request_start = sorted_results[1].2;
        let second_request_end = sorted_results[1].3;
        let second_request_duration = second_request_end.duration_since(second_request_start);
        let last_request_start = sorted_results[2].2;
        let last_request_end = sorted_results[2].3;
        let last_request_duration = last_request_end.duration_since(last_request_start);

        // The first 2 requests should complete after ~100ms (server delay)
        // The last request should complete after ~200ms (waits for first two to finish)
        assert!(first_request_duration >= Duration::from_millis(100) && first_request_duration <= Duration::from_millis(200),
            "First request completed too early (duration: {:?}), semaphore may not be limiting connections properly",
            first_request_duration);
        assert!(second_request_duration >= Duration::from_millis(100) && second_request_duration <= Duration::from_millis(200),
            "Second request completed too early (duration: {:?}), semaphore may not be limiting connections properly",
            second_request_duration);
        assert!(last_request_duration >= Duration::from_millis(200) && last_request_duration <= Duration::from_millis(300),
            "Last request completed too early (duration: {:?}), semaphore may not be limiting connections properly",
            last_request_duration);

        // Verify the semaphore is back to full capacity
        assert_eq!(shared_client.semaphore.available_permits(), 2);
    }
}
