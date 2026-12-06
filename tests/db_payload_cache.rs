use datago::DatagoClient;
use serde_json::json;
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_pass_refreshes_metadata_and_only_valid_payloads_are_cached() {
    let server = MockServer::start().await;
    let origin = server.uri();
    std::env::set_var("DATAROOM_API_URL", format!("{origin}/"));
    std::env::set_var("DATAROOM_API_KEY", "fixture");

    let page = AtomicUsize::new(0);
    Mock::given(method("GET"))
        .and(path("/images/"))
        .respond_with(move |_: &wiremock::Request| {
            let pass = page.fetch_add(1, Ordering::Relaxed);
            let signature = if pass < 2 { "original" } else { "rotated" };
            ResponseTemplate::new(200).set_body_json(json!({
                "results": [{
                    "id": pass.to_string(), "source": "test", "attributes": {},
                    "image_direct_url": format!("{origin}/image?signature={signature}"),
                    "latents": [{
                        "file_direct_url": format!("{origin}/latent"),
                        "latent_type": "binary", "is_mask": false
                    }]
                }],
                "next": null
            }))
        })
        .expect(4)
        .mount(&server)
        .await;

    let mut png = Cursor::new(Vec::new());
    image::RgbImage::new(4, 3)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let image_attempt = AtomicUsize::new(0);
    Mock::given(method("GET"))
        .and(path("/image"))
        .respond_with(move |_: &wiremock::Request| {
            let bytes = if image_attempt.fetch_add(1, Ordering::Relaxed) == 0 {
                vec![0]
            } else {
                png.get_ref().clone()
            };
            ResponseTemplate::new(200).set_body_bytes(bytes)
        })
        .expect(4)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/latent"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(vec![1, 2, 3]))
        .expect(2)
        .mount(&server)
        .await;

    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "source_type": "db", "limit": 10, "samples_buffer_size": 1,
        "source_config": {"sources": "test", "page_size": 1, "cache_dir": root.path(), "cache_max_bytes": 1024}
    }).to_string();
    let first = DatagoClient::new(config.clone());
    let fresh = DatagoClient::new(config);
    for (pass, client) in [&first, &first, &first, &fresh].into_iter().enumerate() {
        client.start();
        let sample = client
            .try_get_sample_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        assert_eq!(sample.id, pass.to_string());
        assert_eq!(sample.image.get_payload().width, 4);
        assert_eq!(sample.latents["binary"].data, [1, 2, 3]);
        assert!(client
            .try_get_sample_timeout(Duration::from_secs(5))
            .unwrap()
            .is_none());
    }
}
