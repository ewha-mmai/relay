# OmniVinci upstream implementation

Source: https://huggingface.co/nvidia/omnivinci/tree/7b3777b1c1f7c4e85f7bdef7b765dee1e76c1b7f

Only the Python implementation required by modeling_vila.py and auto_processor.py
is included. Upstream example scripts and the unused transformers/modeling_utils.py
reference patch are omitted. source_manifest.json records the original SHA256
values of the 19 retained upstream Python files. __init__.py is a local package
marker. Weights, tokenizer data, and model configurations remain in the separately
resolved model snapshot.

Original copyright and license headers are preserved. LICENSE contains Apache
2.0, as declared by the upstream model card and source headers. MODEL_CARD.md
and NVIDIA_OneWay_Noncommercial_License.docx are copied upstream artifacts;
consult these files for the upstream terms and notices.

Local changes: modeling_vila.py and auto_processor.py load VILAConfig directly
from this package instead of executing snapshot configuration code through
AutoConfig. Both loaders explicitly set config.name_or_path to the resolved
snapshot so nested model components use its weights rather than the saved
training-time path. Model and processor classes are imported by evaluation/models/omnivinci.py.
Nested standard Transformers components and all weights/tokenizer assets are
still loaded from the model snapshot. Install requirements.txt before importing
this backbone (including kaldiio, openai-whisper and s2wrapper).

