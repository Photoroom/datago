use datago::DatagoClient;
use serde_json::json;
use std::time::Duration;
use wiremock::matchers::{header, header_exists, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn reads_zarr_slices_from_an_s3_prefix() {
    let s3 = MockServer::start().await;
    std::env::set_var("AWS_ENDPOINT_URL", s3.uri());
    std::env::set_var("AWS_ALLOW_HTTP", "true");
    std::env::set_var("AWS_ACCESS_KEY_ID", "test");
    std::env::set_var("AWS_SECRET_ACCESS_KEY", "test");

    let metadata = json!({
        "zarr_format": 2, "shape": [2, 3], "chunks": [1, 3], "dtype": "|u1",
        "compressor": null, "fill_value": 7, "order": "C", "filters": null
    });
    for (key, bytes) in [
        (".zarray", metadata.to_string().into_bytes()),
        ("0.0", vec![2, 4, 6]),
    ] {
        let key = format!("/bucket/datasets/example.zarr/field/{key}");
        let size = bytes.len();
        let response = |status: u16| {
            ResponseTemplate::new(status)
                .insert_header("etag", "\"fixture\"")
                .insert_header("last-modified", "Mon, 01 Jan 2024 00:00:00 GMT")
        };
        Mock::given(method("HEAD"))
            .and(path(&key))
            .respond_with(response(200).insert_header("content-length", size.to_string()))
            .mount(&s3)
            .await;
        Mock::given(method("GET"))
            .and(path(&key))
            .and(header_exists("authorization"))
            .and(header("range", format!("bytes=0-{}", size - 1)))
            .respond_with(
                response(206)
                    .insert_header("content-range", format!("bytes 0-{}/{size}", size - 1))
                    .set_body_bytes(bytes),
            )
            .mount(&s3)
            .await;
    }

    let mut config = json!({
        "source_type": "zarr",
        "source_config": {"store": "s3://bucket/datasets/example.zarr/", "array": "field"},
        "limit": 10, "samples_buffer_size": 2,
    });
    let whole = DatagoClient::new(config.to_string());
    let next = || {
        whole
            .try_get_sample_timeout(Duration::from_secs(5))
            .unwrap()
    };
    let array = next().unwrap().array.unwrap();
    assert_eq!(array.shape, [2, 3]);
    assert_eq!(*array.data, [2, 4, 6, 7, 7, 7]);
    assert!(next().is_none());

    config["source_config"]["whole_array"] = json!(false);
    assert_slices(&DatagoClient::new(config.to_string()));

    let root = tempfile::tempdir().unwrap();
    let sentinel = root.path().join("another-job");
    std::fs::write(&sentinel, b"keep").unwrap();
    config["source_config"]["cache_dir"] = json!(root.path());
    config["source_config"]["cache_max_bytes"] = json!(1024);
    let reader = DatagoClient::new(config.to_string());
    assert_slices(&reader);
    s3.reset().await;

    // A new client must consult S3 even while another client has the same array cached.
    let fresh = DatagoClient::new(config.to_string());
    assert!(fresh
        .try_get_sample_timeout(Duration::from_secs(5))
        .is_err());
    drop(fresh);
    s3.reset().await;
    reader.start();
    assert_slices(&reader);
    let requests = s3.received_requests().await.unwrap();
    assert!(requests.iter().any(|r| r.url.path().ends_with("/1.0")));
    assert!(requests
        .iter()
        .all(|r| !r.url.path().ends_with("/0.0") && !r.url.path().ends_with("/.zarray")));
    assert_eq!(std::fs::read(sentinel).unwrap(), b"keep");
}

fn assert_slices(client: &DatagoClient) {
    let mut slices = Vec::new();
    while let Some(sample) = client
        .try_get_sample_timeout(Duration::from_secs(5))
        .unwrap()
    {
        let array = sample.array.unwrap();
        assert_eq!(array.shape, [3]);
        slices.push((sample.id, array.data.to_vec()));
    }
    slices.sort();
    assert_eq!(
        slices,
        [
            ("field/0".into(), vec![2, 4, 6]),
            ("field/1".into(), vec![7; 3])
        ]
    );
}
