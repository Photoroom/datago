//! Pipeline data types. Image/configuration types are re-exported for compatibility.

pub use crate::config::{DatagoClientConfig, ImageFormat, SourceType};
pub use crate::http_client::{new_shared_client, SharedClient};
pub use crate::image_payload::{ImagePayload, PythonImagePayload};
pub use crate::python_conversion::sample_to_python_types;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::thread;

#[derive(Debug)]
pub struct DatagoEngine {
    pub(crate) control: crate::pipeline::PipelineControl,
    pub samples_rx: kanal::Receiver<Option<Sample>>,
    pub feeder: Option<thread::JoinHandle<()>>,
    pub worker: Option<thread::JoinHandle<()>>,
}

impl DatagoEngine {
    /// Cancel the producers and discard any buffered output.
    pub fn close(&self) {
        self.control.stop();
    }
}

impl Drop for DatagoEngine {
    fn drop(&mut self) {
        self.close();
        let threads = [self.feeder.take(), self.worker.take()];
        if threads.iter().any(Option::is_some) {
            // Dropping an engine is safe even outside DatagoClient. Joining
            // happens off the caller's thread, including when it holds the GIL.
            crate::client::reap_engine_threads(threads, std::time::Duration::ZERO);
        }
    }
}

#[pyclass]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LatentPayload {
    #[pyo3(get, set)]
    pub data: Vec<u8>,
    #[pyo3(get, set)]
    pub len: usize,
}

/// Helper function to convert ImagePayload to PythonImagePayload
pub fn to_python_image_payload(payload: ImagePayload) -> PythonImagePayload {
    PythonImagePayload::new(payload)
}

/// Helper function to convert a HashMap of ImagePayload to HashMap of PythonImagePayload
pub fn to_python_image_payload_map(
    map: HashMap<String, ImagePayload>,
) -> HashMap<String, PythonImagePayload> {
    map.into_iter()
        .map(|(k, v)| (k, PythonImagePayload::new(v)))
        .collect()
}

/// A C-contiguous array of native-endian, fixed-width numbers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArrayPayload {
    pub data: std::sync::Arc<Vec<u8>>,
    pub shape: Vec<u64>,
    pub dtype: String,
}

impl ArrayPayload {
    pub(crate) fn to_numpy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let owner = Bound::new(
            py,
            crate::python_buffer::SharedImageBuffer {
                data: self.data.clone(),
            },
        )?;
        let array = py
            .import("numpy")?
            .call_method1("frombuffer", (owner, &self.dtype))?;
        Ok(array
            .call_method1("reshape", (self.shape.as_slice(),))?
            .unbind())
    }
}

#[pyclass]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sample {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub array: Option<ArrayPayload>,

    #[pyo3(get, set)]
    pub id: String,

    #[pyo3(get, set)]
    pub source: String,

    #[doc(hidden)]
    pub attributes: HashMap<String, serde_json::Value>,

    #[pyo3(get, set)]
    pub duplicate_state: i32,

    #[pyo3(get, set)]
    pub image: PythonImagePayload,

    #[pyo3(get, set)]
    pub masks: HashMap<String, PythonImagePayload>,

    #[pyo3(get, set)]
    pub additional_images: HashMap<String, PythonImagePayload>,

    #[pyo3(get, set)]
    pub latents: HashMap<String, LatentPayload>,

    #[pyo3(get, set)]
    pub coca_embedding: Vec<f32>,

    #[pyo3(get, set)]
    pub tags: Vec<String>,
}

#[pymethods]
impl Sample {
    #[getter]
    fn array(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.array.as_ref().map(|a| a.to_numpy(py)).transpose()
    }

    #[getter]
    pub fn attributes(&self) -> String {
        serde_json::to_string(&self.attributes).unwrap_or("".to_string())
    }
}

#[derive(Debug, Serialize, Deserialize, Default)]
pub struct CocaEmbedding {
    pub vector: Vec<f32>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct UrlLatent {
    pub file_direct_url: String,
    pub latent_type: String,
    pub is_mask: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinaryFile {
    pub filename: String,
    pub buffer: Vec<u8>,
}

pub struct TarballSample {
    pub name: String,
    pub content: Vec<BinaryFile>,
}

impl TarballSample {
    pub fn is_empty(&self) -> bool {
        self.content.is_empty()
    }

    pub fn add(&mut self, file: BinaryFile) {
        self.content.push(file);
    }

    pub fn iter(&self) -> impl Iterator<Item = &BinaryFile> {
        self.content.iter()
    }

    pub fn new(name: String) -> Self {
        TarballSample {
            name,
            content: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Arc;

    #[test]
    fn dropping_engine_releases_producers_blocked_on_full_queues() {
        let (samples_tx, samples_rx) = kanal::bounded(1);
        let (metadata_tx, metadata_rx) = kanal::bounded(1);
        samples_tx.send(None).unwrap();
        metadata_tx.send(serde_json::Value::Null).unwrap();
        let control = crate::pipeline::PipelineControl::new(samples_rx.clone());
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (finished_tx, finished_rx) = std::sync::mpsc::channel();
        let (feeder_started, feeder_finished) = (started_tx.clone(), finished_tx.clone());
        // Blocking sends: only closing the queues can release these producers.
        let feeder = control.spawn_feeder(metadata_tx, 1, move |metadata_tx| async move {
            feeder_started.send(()).unwrap();
            assert!(metadata_tx.send(serde_json::Value::Null).is_err());
            feeder_finished.send(()).unwrap();
            Ok(())
        });
        let worker =
            control.spawn_worker(metadata_rx, samples_tx, 1, move |_, _, samples_tx, _| {
                started_tx.send(()).unwrap();
                assert!(samples_tx.send(None).is_err());
                finished_tx.send(()).unwrap();
                Ok(crate::worker_utils::WorkerEnd::Cancelled)
            });
        for _ in 0..2 {
            started_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
        }
        let engine = DatagoEngine {
            control,
            samples_rx: samples_rx.clone(),
            feeder: Some(feeder),
            worker: Some(worker),
        };
        drop(engine);
        for _ in 0..2 {
            finished_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("dropping the engine did not cancel its producers");
        }
    }

    #[test]
    fn test_latent_payload_creation() {
        let data = vec![1, 2, 3, 4, 5];
        let payload = LatentPayload {
            data: data.clone(),
            len: data.len(),
        };

        assert_eq!(payload.data, data);
        assert_eq!(payload.len, 5);
    }

    #[test]
    fn test_image_payload_creation() {
        let payload = ImagePayload {
            data: Arc::new(vec![255, 0, 128]),
            original_height: 100,
            original_width: 100,
            height: 50,
            width: 50,
            channels: 3,
            bit_depth: 8,
            is_encoded: false,
        };

        assert_eq!(payload.original_height, 100);
        assert_eq!(payload.original_width, 100);
        assert_eq!(payload.height, 50);
        assert_eq!(payload.width, 50);
        assert_eq!(payload.channels, 3);
        assert_eq!(payload.bit_depth, 8);
        assert_eq!(payload.data.len(), 3);
        assert!(!payload.is_encoded);
        let serialized = serde_json::to_value(&payload).unwrap();
        assert_eq!(serialized["data"], serde_json::json!([255, 0, 128]));
        let restored: ImagePayload = serde_json::from_value(serialized).unwrap();
        assert_eq!(restored.data, payload.data);
    }

    #[test]
    fn test_image_payload_clones_share_pixels_and_serde_keeps_byte_array_format() {
        let payload = ImagePayload {
            data: Arc::new(vec![1, 2, 3]),
            original_height: 1,
            original_width: 1,
            height: 1,
            width: 1,
            channels: 3,
            bit_depth: 8,
            is_encoded: false,
        };
        let clone = payload.clone();
        assert!(Arc::ptr_eq(&payload.data, &clone.data));

        let json = serde_json::to_value(&payload).unwrap();
        assert_eq!(json["data"], serde_json::json!([1, 2, 3]));
        let restored: ImagePayload = serde_json::from_value(json).unwrap();
        assert_eq!(restored.data.as_ref(), &[1, 2, 3]);
        assert!(!Arc::ptr_eq(&payload.data, &restored.data));
    }

    #[test]
    fn test_sample_attributes_json() {
        let mut attributes = HashMap::new();
        attributes.insert(
            "caption".to_string(),
            serde_json::Value::String("test caption".to_string()),
        );
        attributes.insert(
            "score".to_string(),
            serde_json::Value::Number(serde_json::Number::from_f64(0.85).unwrap()),
        );

        let sample = Sample {
            array: None,
            id: "test_id".to_string(),
            source: "test_source".to_string(),
            attributes,
            duplicate_state: 0,
            image: to_python_image_payload(ImagePayload {
                data: Arc::new(Vec::<u8>::new()),
                original_height: 100,
                original_width: 100,
                height: 100,
                width: 100,
                channels: 3,
                bit_depth: 8,
                is_encoded: false,
            }),
            masks: HashMap::new(),
            additional_images: HashMap::new(),
            latents: HashMap::new(),
            coca_embedding: vec![],
            tags: vec!["tag1".to_string(), "tag2".to_string()],
        };

        let attributes_json = sample.attributes();
        assert!(attributes_json.contains("caption"));
        assert!(attributes_json.contains("test caption"));
        assert!(attributes_json.contains("score"));
        assert!(attributes_json.contains("0.85"));
    }

    #[test]
    fn test_sample_empty_attributes() {
        let sample = Sample {
            array: None,
            id: "test_id".to_string(),
            source: "test_source".to_string(),
            attributes: HashMap::new(),
            duplicate_state: 0,
            image: to_python_image_payload(ImagePayload {
                data: Arc::new(Vec::<u8>::new()),
                original_height: 100,
                original_width: 100,
                height: 100,
                width: 100,
                channels: 3,
                bit_depth: 8,
                is_encoded: false,
            }),
            masks: HashMap::new(),
            additional_images: HashMap::new(),
            latents: HashMap::new(),
            coca_embedding: vec![],
            tags: vec![],
        };

        let attributes_json = sample.attributes();
        assert_eq!(attributes_json, "{}");
    }

    #[test]
    fn test_coca_embedding_default() {
        let embedding = CocaEmbedding::default();
        assert!(embedding.vector.is_empty());
    }

    #[test]
    fn test_url_latent_creation() {
        let url_latent = UrlLatent {
            file_direct_url: "https://example.com/image.jpg".to_string(),
            latent_type: "masked_image".to_string(),
            is_mask: false,
        };

        assert_eq!(url_latent.file_direct_url, "https://example.com/image.jpg");
        assert_eq!(url_latent.latent_type, "masked_image");
        assert!(!url_latent.is_mask);
    }

    #[test]
    fn test_shared_client_creation() {
        let client = new_shared_client(10);
        assert_eq!(client.semaphore.available_permits(), 10);
    }

    #[test]
    fn test_binary_file_creation() {
        let file = BinaryFile {
            filename: "test.txt".to_string(),
            buffer: vec![72, 101, 108, 108, 111], // "Hello" in bytes
        };

        assert_eq!(file.filename, "test.txt");
        assert_eq!(file.buffer, vec![72, 101, 108, 108, 111]);
    }

    #[test]
    fn test_tarball_sample_empty() {
        let sample = TarballSample::new("test_sample".to_string());
        assert!(sample.is_empty());
        assert_eq!(sample.name, "test_sample");
        assert_eq!(sample.content.len(), 0);
    }

    #[test]
    fn test_tarball_sample_add_file() {
        let mut sample = TarballSample::new("test_sample".to_string());
        let file = BinaryFile {
            filename: "test.txt".to_string(),
            buffer: vec![1, 2, 3, 4, 5],
        };

        sample.add(file);
        assert!(!sample.is_empty());
        assert_eq!(sample.content.len(), 1);
        assert_eq!(sample.content[0].filename, "test.txt");
    }

    #[test]
    fn test_tarball_sample_iterator() {
        let mut sample = TarballSample::new("test_sample".to_string());

        let file1 = BinaryFile {
            filename: "file1.txt".to_string(),
            buffer: vec![1, 2, 3],
        };
        let file2 = BinaryFile {
            filename: "file2.txt".to_string(),
            buffer: vec![4, 5, 6],
        };

        sample.add(file1);
        sample.add(file2);

        let files: Vec<&BinaryFile> = sample.iter().collect();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].filename, "file1.txt");
        assert_eq!(files[1].filename, "file2.txt");
    }

    #[test]
    fn test_source_type_deserialization() {
        let json_db = r#""db""#;
        let json_file = r#""file""#;
        let json_webdataset = r#""webdataset""#;

        let source_db: SourceType = serde_json::from_str(json_db).unwrap();
        let source_file: SourceType = serde_json::from_str(json_file).unwrap();
        let source_wds: SourceType = serde_json::from_str(json_webdataset).unwrap();

        matches!(source_db, SourceType::Db);
        matches!(source_file, SourceType::File);
        matches!(source_wds, SourceType::WebDataset);
    }

    #[test]
    fn test_datago_client_config_deserialization() {
        let config_json = r#"{
            "source_type": "file",
            "source_config": {"root_path": "/tmp"},
            "limit": 100,
            "samples_buffer_size": 10
        }"#;

        let config: DatagoClientConfig = serde_json::from_str(config_json).unwrap();
        matches!(config.source_type, SourceType::File);
        assert_eq!(config.limit, 100);
        assert_eq!(config.samples_buffer_size, 10);
        assert!(config.image_config.is_none());
    }

    #[test]
    fn test_datago_client_config_default_source_type() {
        let config_json = r#"{
            "source_config": {"root_path": "/tmp"},
            "limit": 100,
            "samples_buffer_size": 10
        }"#;

        let config: DatagoClientConfig = serde_json::from_str(config_json).unwrap();
        matches!(config.source_type, SourceType::Db);
    }
}
