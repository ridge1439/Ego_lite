# Ego_lite inference runtime

The `ego_lite` Python package loads the paired checkpoint through `loading.py`. Its checkpoint translator resolves the embedded network factory, state processor and observation transforms to the local implementations. `inference.py` connects the camera layout, per-environment history and cached-video action sampler. XPolicyLab calls the adapter in the parent directory. [Installation and evaluation](../README.md) · [License](LICENSE) · [Upstream notices](THIRD_PARTY_NOTICES.md)
