import re
import os
import sys
import json
import logging
import argparse
import subprocess
from pathlib import Path

import transformers
from transformers.utils.hub import cached_file
from transformers import AutoTokenizer

from loilv_logging.logging_utils import do_setup_logging
from loilv_file_search.search_files import scan_files

do_setup_logging()
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path_or_id",
        "-m",
        required=True,
    )
    parser.add_argument("--asset_dir", default="assets/hf_models")
    args = parser.parse_args()

    resolved_config_file = cached_file(args.model_path_or_id, "config.json")
    with open(resolved_config_file, "r", encoding="utf-8") as reader:
        config = json.load(reader)

    model_class = config["architectures"][0]
    models_dir = Path(transformers.__path__[0]) / "models"
    search_results = scan_files(
        str(models_dir),
        search_pattern="class {}".format(model_class),
        include_file_pattern=r"modeling_.*\.py",
    )
    if len(search_results) == 0:
        raise Exception(
            "Found no matching files that define the class {}".format(model_class)
        )
    if len(search_results) > 1:
        raise Exception(
            "Found more than one matching files that define the class {}".format(
                model_class
            )
        )

    model_class_file = search_results[0]
    match = re.search(r"(?P<rel_class_file_path>transformers/.*)", model_class_file)
    if not match:
        raise Exception(
            "Cannot determine the relative path of the file {} to the installed `transformers` directory".format(
                model_class_file
            )
        )
    rel_class_file_path = match.group("rel_class_file_path")
    module_to_import = re.sub(r"/", ".", rel_class_file_path)
    module_to_import = re.sub(r"\.py$", "", module_to_import)
    import_statement = "from {} import {}".format(module_to_import, model_class)
    exec(import_statement)

    globals()[model_class] = locals()[model_class]
    model_class_obj = globals()[model_class]

    model = model_class_obj.from_pretrained(args.model_path_or_id)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path_or_id)

    if os.path.exists(args.model_path_or_id):
        output_dir = args.model_path_or_id
    else:
        output_dir = str(Path(args.asset_dir) / args.model_path_or_id)

    logger.info("Saving model related files to assets dir...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Saved model related files to {}".format(output_dir))

    subprocess.run(args=[sys.executable, "convert_hf_to_gguf.py", output_dir])


if __name__ == "__main__":
    main()
