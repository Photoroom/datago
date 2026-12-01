//! Read a local Zarr array one leading-axis index at a time.
use crate::source::{check_partition, default_world_size, Source, SourceContext};
use crate::structs::{ArrayPayload, ImagePayload, PythonImagePayload, Sample};
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;
use zarrs::array::Array;
use zarrs::array_subset::ArraySubset;
use zarrs::filesystem::FilesystemStore;

#[derive(Deserialize)]
pub(crate) struct Config {
    store: PathBuf,
    array: String,
    #[serde(default)]
    rank: usize,
    #[serde(default = "default_world_size")]
    world_size: usize,
}

pub(crate) struct ZarrSource {
    config: Config,
    array: Arc<Array<FilesystemStore>>,
    dtype: String,
}

impl Source for ZarrSource {
    const NAME: &'static str = "zarr";
    type Config = Config;
    type Item = u64;

    fn new(config: Config, _: &SourceContext) -> Result<Self, String> {
        check_partition(config.rank, config.world_size)?;
        let store = FilesystemStore::new(&config.store).map_err(|e| e.to_string())?;
        let path = format!("/{}", config.array.trim_matches('/'));
        let array = Array::open(Arc::new(store), &path)
            .map_err(|e| format!("cannot open {path} in {}: {e}", config.store.display()))?;
        if array.shape().is_empty() {
            return Err("array needs a leading sample axis".into());
        }
        let dtype = array.data_type().name();
        if !matches!(
            dtype.as_str(),
            "int8"
                | "int16"
                | "int32"
                | "int64"
                | "uint8"
                | "uint16"
                | "uint32"
                | "uint64"
                | "float16"
                | "float32"
                | "float64"
                | "bool"
        ) {
            return Err(format!("unsupported array dtype {dtype}"));
        }
        Ok(Self {
            config,
            array: Arc::new(array),
            dtype,
        })
    }

    async fn enumerate(&self, items: kanal::Sender<u64>) -> Result<(), String> {
        for index in
            (self.config.rank as u64..self.array.shape()[0]).step_by(self.config.world_size)
        {
            if items.as_async().send(index).await.is_err() {
                break;
            }
        }
        Ok(())
    }

    async fn load(&self, index: u64) -> Result<Sample, ()> {
        let array = self.array.clone();
        let id = format!("{}/{}", self.config.array.trim_matches('/'), index);
        let data = tokio::task::spawn_blocking(move || {
            let mut ranges: Vec<_> = array.shape().iter().map(|&len| 0..len).collect();
            ranges[0] = index..index + 1;
            if ranges.iter().any(|r| r.is_empty()) {
                return Ok(Vec::new());
            }
            let bytes = array.retrieve_array_subset(&ArraySubset::new_with_ranges(&ranges))?;
            Ok::<_, zarrs::array::ArrayError>(bytes.into_fixed()?.into_owned())
        })
        .await;
        let bytes = match data {
            Ok(result) => result.map_err(|e| log::warn!("skipping Zarr sample {id}: {e}"))?,
            Err(e) if e.is_panic() => std::panic::resume_unwind(e.into_panic()),
            Err(e) => {
                log::warn!("Zarr read {id} cancelled: {e}");
                return Err(());
            }
        };
        Ok(Sample {
            id,
            source: Self::NAME.into(),
            array: Some(ArrayPayload {
                data: Arc::new(bytes),
                shape: self.array.shape()[1..].into(),
                dtype: self.dtype.clone(),
            }),
            image: PythonImagePayload::new(ImagePayload::default()),
            additional_images: Default::default(),
            masks: Default::default(),
            attributes: Default::default(),
            tags: vec![],
            coca_embedding: vec![],
            duplicate_state: 0,
            latents: Default::default(),
        })
    }
}
