use datago::DatagoClient;
use serde_json::json;
use std::time::Duration;
use wiremock::matchers::{header_exists, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

// AmazonS3Builder reads process-wide credentials and endpoint settings.
static ENV: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn mock_s3() -> (tokio::sync::MutexGuard<'static, ()>, MockServer) {
    let guard = ENV.lock().await;
    let s3 = MockServer::start().await;
    std::env::set_var("AWS_ENDPOINT_URL", s3.uri());
    std::env::set_var("AWS_ALLOW_HTTP", "true");
    std::env::set_var("AWS_ACCESS_KEY_ID", "test");
    std::env::set_var("AWS_SECRET_ACCESS_KEY", "test");

    std::env::set_var("DATAGO_MAX_TASKS", "2");
    (guard, s3)
}

async fn mount_object(s3: &MockServer, key: &str, bytes: Vec<u8>) {
    Mock::given(method("GET"))
        .and(path(key))
        .and(header_exists("authorization"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("etag", "\"fixture\"")
                .insert_header("last-modified", "Mon, 01 Jan 2024 00:00:00 GMT")
                .set_body_bytes(bytes),
        )
        .mount(s3)
        .await;
}

#[tokio::test]
async fn reads_zarr_slices_from_an_s3_prefix() {
    let (_env, s3) = mock_s3().await;
    let metadata = json!({
        "zarr_format": 2, "shape": [2, 3], "chunks": [1, 3], "dtype": "|u1",
        "compressor": null, "fill_value": 7, "order": "C", "filters": null
    });
    for (key, bytes) in [
        (".zarray", metadata.to_string().into_bytes()),
        ("0.0", vec![2, 4, 6]),
    ] {
        let key = format!("/bucket/datasets/example.zarr/field/{key}");
        mount_object(&s3, &key, bytes).await;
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

async fn mount_image(s3: &MockServer, store: &str, pixels: &[u8]) {
    let metadata = json!({
        "zarr_format": 2, "shape": [1, pixels.len()], "chunks": [1, pixels.len()],
        "dtype": "|u1", "compressor": null, "fill_value": 0, "order": "C", "filters": null
    });
    mount_object(
        s3,
        &format!("{store}/0/.zarray"),
        metadata.to_string().into_bytes(),
    )
    .await;
    mount_object(s3, &format!("{store}/0/0.0"), pixels.to_vec()).await;
}

async fn mount_listing(s3: &MockServer) {
    let listing = "<ListBucketResult>
        <CommonPrefixes><Prefix>images/b.ome.zarr/</Prefix></CommonPrefixes>
        <CommonPrefixes><Prefix>images/ignored/</Prefix></CommonPrefixes>
        <CommonPrefixes><Prefix>images/a.ome.zarr/</Prefix></CommonPrefixes>
        </ListBucketResult>";
    Mock::given(method("GET"))
        .and(path("/bucket"))
        .and(query_param("list-type", "2"))
        .and(query_param("prefix", "images/"))
        .and(query_param("delimiter", "/"))
        .and(header_exists("authorization"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(listing, "application/xml"))
        .expect(1)
        .mount(s3)
        .await;
}

fn multi_reader(options: serde_json::Value) -> DatagoClient {
    DatagoClient::new(
        json!({"source_type": "zarr", "source_config": options,
        "limit": 100, "samples_buffer_size": 2})
        .to_string(),
    )
}

fn images(reader: &DatagoClient) -> Vec<(String, Vec<u8>)> {
    let mut images = Vec::new();
    while let Some(sample) = reader
        .try_get_sample_timeout(Duration::from_secs(5))
        .unwrap()
    {
        let array = sample.array.unwrap();
        assert_eq!(array.shape, [1, array.data.len() as u64]);
        images.push((sample.id, array.data.to_vec()));
    }
    images.sort();
    images
}

#[tokio::test]
async fn directory_reuses_namespaced_metadata_and_chunks_after_restart() {
    let (_env, s3) = mock_s3().await;
    // The disk cache intentionally drops inserts if its writer is busy.
    std::env::set_var("DATAGO_MAX_TASKS", "1");
    mount_listing(&s3).await;
    mount_image(&s3, "/bucket/images/b.ome.zarr", &[8, 7, 6, 5]).await;
    mount_image(&s3, "/bucket/images/a.ome.zarr", &[1, 2, 3]).await;
    let dir = tempfile::tempdir().unwrap();
    let reader = multi_reader(json!({"store": "s3://bucket/images/",
        "cache_dir": dir.path(), "cache_max_bytes": 8192}));
    let expected = [
        ("a.ome.zarr/0".into(), vec![1, 2, 3]),
        ("b.ome.zarr/0".into(), vec![8, 7, 6, 5]),
    ];
    assert_eq!(images(&reader), expected);
    s3.verify().await;
    s3.reset().await;
    // Discovery is fresh on every pass. Only the listing remains on S3.
    mount_listing(&s3).await;
    reader.start();
    assert_eq!(images(&reader), expected);
    let requests = s3.received_requests().await.unwrap();
    assert!(requests.iter().all(|r| r.url.path() == "/bucket"
        || (!r.url.path().ends_with("/0.0") && !r.url.path().ends_with(".zarr/0/.zarray"))));
    assert!(requests.iter().all(|r| !r.url.path().contains("ignored/")));
}

#[tokio::test]
async fn reads_s3_manifest_and_keeps_equal_store_names_in_different_buckets_distinct() {
    let (_env, s3) = mock_s3().await;
    let manifest = " s3://bucket/shared.zarr  \r\n\ns3://other/shared.zarr/\n";
    let remote_manifest = format!("{manifest}nested/sibling.zarr/\n");
    Mock::given(method("GET"))
        .and(path("/bucket/lists/input.txt"))
        .and(header_exists("authorization"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("last-modified", "Mon, 01 Jan 2024 00:00:00 GMT")
                .insert_header("etag", "\"manifest\"")
                .set_body_string(remote_manifest),
        )
        .mount(&s3)
        .await;
    mount_image(&s3, "/bucket/shared.zarr", &[10]).await;
    mount_image(&s3, "/other/shared.zarr", &[20]).await;
    mount_image(&s3, "/bucket/lists/nested/sibling.zarr", &[30]).await;
    let reader = multi_reader(json!({"store": "s3://bucket/lists/input.txt"}));
    let expected = [
        ("s3://bucket/shared.zarr/0".into(), vec![10]),
        ("s3://other/shared.zarr/0".into(), vec![20]),
    ];
    let mut remote_expected = vec![("nested/sibling.zarr/0".into(), vec![30])];
    remote_expected.extend_from_slice(&expected);
    assert_eq!(images(&reader), remote_expected);

    // A local manifest of remote stores can use one disk cache too. There is
    // no S3 listing or manifest to remount after resetting the entire server.
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("stores.txt");
    std::fs::write(&file, manifest).unwrap();
    std::env::set_var("DATAGO_MAX_TASKS", "1");
    let reader =
        multi_reader(json!({"store": file, "cache_dir": dir.path(), "cache_max_bytes": 8192}));
    assert_eq!(images(&reader), expected);
    s3.reset().await;
    reader.start();
    assert_eq!(images(&reader), expected);
    assert!(s3.received_requests().await.unwrap().iter().all(|r| r
        .url
        .path()
        .ends_with("/zarr.json")
        || r.url.path().ends_with("/.zattrs")));
}

#[tokio::test]
async fn whole_objects_use_one_get_without_head_or_range_in_both_collection_modes() {
    let (_env, s3) = mock_s3().await;
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("stores.txt");
    std::fs::write(&manifest, "s3://bucket/image.zarr").unwrap();

    for whole in [true, false] {
        mount_image(&s3, "/bucket/image.zarr", &[1, 2, 3]).await;
        let reader = multi_reader(json!({"store": manifest, "whole_array": whole}));
        let sample = reader
            .try_get_sample_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        assert_eq!(*sample.array.unwrap().data, [1, 2, 3]);
        assert!(reader
            .try_get_sample_timeout(Duration::from_secs(5))
            .unwrap()
            .is_none());

        let requests = s3.received_requests().await.unwrap();
        for path in ["/bucket/image.zarr/0/.zarray", "/bucket/image.zarr/0/0.0"] {
            let hits: Vec<_> = requests.iter().filter(|r| r.url.path() == path).collect();
            assert_eq!(hits.len(), 1, "{path}, whole_array={whole}");
            assert_eq!(hits[0].method, "GET");
            assert!(!hits[0].headers.contains_key("range"));
        }
        s3.reset().await;
    }
}

#[tokio::test]
async fn child_metadata_access_denial_fails_whole_array_and_slice_passes() {
    let (_env, s3) = mock_s3().await;
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("remote.txt");
    std::fs::write(&manifest, "s3://bucket/denied.zarr").unwrap();
    Mock::given(method("GET"))
        .and(path("/bucket/denied.zarr/0/zarr.json"))
        .respond_with(ResponseTemplate::new(403))
        .mount(&s3)
        .await;
    for whole in [true, false] {
        let reader = multi_reader(json!({"store": manifest, "whole_array": whole}));
        let error = reader
            .try_get_sample_timeout(Duration::from_secs(5))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("S3 read failed for array /0 in s3://bucket/denied.zarr"),
            "{error}"
        );
        assert!(error.contains("403"), "{error}");
    }
}

#[tokio::test]
async fn incomplete_s3_credentials_fail_collection_passes() {
    let (_env, _s3) = mock_s3().await;
    std::env::remove_var("AWS_SECRET_ACCESS_KEY");
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("stores.txt");
    std::fs::write(&manifest, "s3://bucket/image.zarr").unwrap();
    for whole in [true, false] {
        let reader = multi_reader(json!({"store": manifest, "whole_array": whole}));
        let error = reader
            .try_get_sample_timeout(Duration::from_secs(5))
            .unwrap_err()
            .to_string();
        assert!(error.contains("s3://bucket/image.zarr"), "{error}");
        assert!(error.contains("Missing SecretAccessKey"), "{error}");
    }
}

#[tokio::test]
async fn failed_chunk_reads_are_fatal_even_after_opening_metadata() {
    let (_env, s3) = mock_s3().await;
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("remote.txt");
    std::fs::write(&manifest, "s3://bucket/fov_0403.zarr").unwrap();
    Mock::given(method("GET"))
        .and(path("/bucket/fov_0403.zarr/0/0.0"))
        .respond_with(ResponseTemplate::new(400))
        .with_priority(1)
        .mount(&s3)
        .await;
    mount_image(&s3, "/bucket/fov_0403.zarr", &[1, 2, 3]).await;
    for whole in [true, false] {
        let reader = multi_reader(json!({"store": manifest, "whole_array": whole}));
        let error = reader
            .try_get_sample_timeout(Duration::from_secs(5))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("S3 read failed") && error.contains("400"),
            "{error}"
        );
    }
}
