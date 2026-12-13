#!/usr/bin/env python
import argparse
import re
import os
import signal
import sys
import torch
from transformers import AutoModel, AutoTokenizer, EsmcModel, T5EncoderModel
from Bio import SeqIO

from utils.pooling import avg_pooling
from utils.storage import H5Writer, seq_key

EMBTYPES_TO_FUNC = {
    "avgpool": avg_pooling,
}

PLMS_DICT = {
    # Rostlab models
    "prott5": {
        "name": "Rostlab/prot_t5_xl_uniref50",
        "n_transformer_layers": 24},

    # ESM2 models
    "esm2_8m": {
        "name": "facebook/esm2_t6_8M_UR50D",
        "n_transformer_layers": 6,
    },
    "esm2_650m": {
        "name": "facebook/esm2_t33_650M_UR50D",
        "n_transformer_layers": 33,
    },

    "esm2_3b": {
        "name": "facebook/esm2_t36_3B_UR50D",
        "n_transformer_layers": 36,
    },

    "esm2_15b": {                           # NOT IMPLEMENTED...
        "name": "facebook/esm2_t48_15B_UR50D",
        "n_transformer_layers": 48,
    },

    # ESMC (Cambrian) Models
    "esmc_300m": {
        "name": "biohub/ESMC-300M",
        "n_transformer_layers": 30,
    },

    "esmc_600m":{
        "name": "biohub/ESMC-600M",
        "n_transformer_layers": 36,
    },

    "esmc_6b": {
        "name": "biohub/ESMC-6B",
        "n_transformer_layers": 80,
    },


}

def check_layer(layer: int, model_name: str) -> None:

    """Checks layer consistency; raises an error if the layer is not valid for the model."""

    if not isinstance(layer, int):
        raise TypeError("layer must be an integer.")

    if model_name not in PLMS_DICT:
        raise KeyError(f"Unknown model '{model_name}'.")

    if layer < -1:
        raise ValueError(
            f"Only -1 is allowed as negative index (selected layer = {layer})."
        )

    # n_layers refers to the number of embedding layer + transformer layers of the model:
    #   hidden_states[0] = embedding output
    #   hidden_states[1..n_layers] = transformer layers
    n_layers = PLMS_DICT[model_name]["n_transformer_layers"]


    if layer == n_layers:
        raise ValueError(f"Please use -1 to extract the last layer, (selected layer = {layer}).")

    if layer > n_layers:
        raise ValueError(f"{model_name} has valid hidden state indices in [0, {n_layers}], (selected layer = {layer}).")

    print(f"Extracting layer {layer} from model {model_name}...")

def id_cleaner(header: str) -> str:
    """Extracts the main identifier from a FASTA header

    Examples:
    - '>O14880' -> 'O14880'
    - '>sp|O14880' -> 'O14880'
    - '>sp|O14880|MGST3_HUMAN' -> 'O14880'
    - '>tr|A0A024RBG1|A0A024RBG1_HUMAN Glutathione S-transferase 3, mitochondrial OS=Homo sapiens OX=9606 GN=MGST3 PE=1 SV=1' -> 'A0A024RBG1'
    - '>NP_001234.1' -> 'NP_001234.1'
    """
    if header.startswith(">"):
         header = header[1:]

    header = header.split()[0]

    if "|" in header:
        identifier = header.split("|")[1]
    else:
        identifier = header

    # Replaces strange characters from the identifier for safe files saving
    return re.sub(r'[\\/*?:"<>|]', "_", identifier)

def load_model_and_tokenizer(model_name, device):
    '''
    Loads HuggingFace tokenizer and pretrained plms
    '''
    print(f'Loading {model_name}...')

    # Loading the model tokenizer; it is used to allow the model to map each residue in the plm's vocabulary
    tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)

    model_name_lower = model_name.lower()       # store a lowercase version od the model_name for more control

    # plms handling: all hidden layers are requested (output_hidden_states=True)
    if "t5" in model_name_lower:
            model = T5EncoderModel.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                output_hidden_states=True
                )

    elif 'esmc' in model_name_lower:
        model = EsmcModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            output_hidden_states=True
            )

    elif 'esm2' in model_name_lower:                  # ESM2_15B is handled differently because he is fat (60 G)
        if 'esm2_t48_15B_UR50D' in model_name:
            model = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto",              # lowers memory burden
                low_cpu_mem_usage=True,         # lowers memory burden
                output_hidden_states=True
                )
        else:
            model = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                output_hidden_states=True
                )

    else:   # Work in progress
        raise ValueError(f'{model_name} not supported. Exit...')

    # all models except ESM2_15B are moved to the requested device
    if 'esm2_t48_15B_UR50D' not in model_name:
        model.to(device)

    model.eval()            # evaluation mode; no parameter will be tuned
    return tokenizer, model

def args_parser():
    parser = argparse.ArgumentParser(
        description="Extracts Embeddings from a fasta file. \
        With --format h5 the model and the layer are part of the output path \
        (<opath>/<model_name>/layer<L>/<name>.h5). \
        WARNING: with --format pt the .pt filenames do not report the LAYER information, \
        please consider naming Directories differently (es. ProtT5_layer0/, ProtT5_layer15)"
    )
    parser.add_argument(
        "--fasta", required=True, help="Path to the FASTA file"
    )
    parser.add_argument(
        "--opath", required=True, help="Directory for embeddings storage"
    )
    parser.add_argument(
        "--model_name",
        default="esm2_8m",
        choices=[
             'prott5',
            'esm2_8m',
            'esm2_650m',
            'esm2_3b',
            'esm2_15b',
            'esmc_300m',
            'esmc_600m',
            'esmc_6b',
            ],
        help="Model ID in Hugging Face. Default = %(default)s",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=-1,
        help="Layer index to extract embeddings from (-1 for the last layer, 0 for embedding layer, 1+ for transformer layers). \
                WARNING: for last layer extraction use the -1 notation; for the other layers please use the non-negative notation\
                Default = %(default)s"
    )
    parser.add_argument(
        "--emb_types",
        type=str,
        nargs="+",
        default=['pertok'],
        choices=["pertok", "avgpool"],
        help='Types of embeddings returned (pt format only). Default = %(default)s'
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help='Batch size. Default = %(default)s'
    )

    parser.add_argument("--format", choices=["pt", "h5"], default="pt",
                        help="pt: one file per protein (legacy); h5: a single HDF5 file. Default = %(default)s")

    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16",
                        help="h5 only: precision used to store the embeddings on disk. Default = %(default)s")

    parser.add_argument("--resume", action="store_true",
                        help="h5 only: keep the sequences already in the file (or in an interrupted .tmp) and compute only the missing ones")

    parser.add_argument("--h5_name", default=None,
                        help="h5 only: name of the .h5 file without extension (default: FASTA file name)")

    args = parser.parse_args()

    # Reject option combinations that would otherwise be silently ignored
    if args.format == "pt" and (args.resume or args.h5_name):
        parser.error("--resume and --h5_name require --format h5")
    if args.format == "h5" and args.emb_types != ["pertok"]:
        # The h5 file always contains both the per-token embeddings (pertok/) and their mean (mean/)
        print("NOTE: --emb_types is ignored with --format h5 (pertok and mean are always saved)")

    return args

def main():
    #### DATA PREPARATION ######
    args = args_parser()                                            # Arguments extraction
    device = "cuda" if torch.cuda.is_available() else "cpu"         # GPU/CPU procedures
    print(f"Device: {device}")

    #### WORK IN PROGRESS #####
    if args.model_name == "esm2_15b":
        raise NotImplementedError("ESM2_15B is not supported yet.")
    ###########################

    check_layer(int(args.layer), args.model_name)                   # Ensures coherent embedding extraction of the related plm

    model_name: str = PLMS_DICT[args.model_name]["name"]            # Extracs the HugingFace model name from the PLM_DICT

    os.makedirs(args.opath, exist_ok=True)                          # Creates the output directory if it does not exist already

    tokenizer, model = load_model_and_tokenizer(model_name, device) # Returns HuggingFace tokenizer and plm

    # Use Biopython to parse FASTA file and extract sequences
    records: list = list(SeqIO.parse(args.fasta, "fasta"))
    # sort the sequences by length; this will help with memory burden after padding
    records.sort(key=lambda r: len(r.seq))

    #### MODEL-DEPENDENT SETTINGS (computed once, they do not change between batches) ######
    # ProtT5 needs a different input format (see batch_seqs below)
    is_t5: bool = "t5" in model_name.lower()
    # Token ids to remove from the model output: sequence delimiters (<cls>/<bos>, <eos>) and padding.
    # Tokenizers that do not define one of these return None, which is removed from the set.
    # <unk> is kept on purpose: it still stands for one residue, dropping it would shift
    # the embeddings with respect to per-residue labels
    drop_ids = {tokenizer.cls_token_id, tokenizer.bos_token_id,
                tokenizer.eos_token_id, tokenizer.pad_token_id} - {None}
    drop_ids = torch.tensor(sorted(drop_ids), device=device)

    #### H5 OUTPUT SETUP ######
    writer = None
    if args.format == "h5":
        # File name: --h5_name if given, else the FASTA file name without extension
        name = args.h5_name or os.path.splitext(os.path.basename(args.fasta))[0]
        # Model and layer are part of the path, so different layers never overwrite each other
        h5_path = os.path.join(args.opath, args.model_name, f"layer{args.layer}", f"{name}.h5")
        # The writer works on <h5_path>.tmp; the final .h5 appears only when writer.close() is called
        writer = H5Writer(h5_path, dtype=args.dtype, resume=args.resume, metadata={
            "model": model_name, "model_key": args.model_name,
            "layer": args.layer, "fasta": os.path.abspath(args.fasta)})

    # SLURM sends SIGTERM when the job hits its time limit (or on scancel). By default Python
    # would die immediately; converting it into SystemExit lets the except block below run.
    # The handler runs between Python instructions, never in the middle of an HDF5 write.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(1))

    try:
        if writer is not None:
            # Skip sequences already stored (with --resume) before using the GPU.
            # If a sequence is already there under another ID, only the new ID is recorded.
            todo = []
            for r in records:
                k = seq_key(r.seq)
                if writer.has(k):
                    writer.add_id(k, id_cleaner(r.id))
                else:
                    todo.append(r)
            print(f"FASTA records already stored: {len(records) - len(todo)}, to compute: {len(todo)}")
            records = todo

        #### EXTRACTION PROCEDURE ######
        with torch.no_grad():   # Inference mode
            for i in range(0, len(records), args.batch_size):           # Loops over the sequences, one batch at a time
                batch = records[i : i + args.batch_size]                # extracts the entries of the batch

                # Builds the list of sequences, upper-cased so that lower-case letters are not read as unknown tokens.
                # ProtT5 expects space-separated residues and X in place of the rare amino acids U, Z, O, B
                batch_seqs: list = [
                    " ".join(re.sub(r"[UZOB]", "X", str(r.seq).upper()))
                    if is_t5
                    else str(r.seq).upper()
                    for r in batch
                ]

                # the sequences are parsed with the tokenizer adding padding
                inputs = tokenizer(batch_seqs, padding=True, return_tensors="pt").to(device)
                # extracts the embeddings of every layer (output_hidden_states=True)
                outputs = model(**inputs, output_hidden_states=True)
                # extracts the desired layer
                token_embeddings = outputs.hidden_states[args.layer] if int(args.layer) != -1 else outputs.last_hidden_state

                for idx, rec in enumerate(batch):               # looping over the records of the batch
                    protein_id = id_cleaner(rec.id)             # cleans the identifier
                    input_ids = inputs["input_ids"][idx]        # token ids of this sequence (padded)

                    ## SPECIAL TOKENS AND PADDING HANDLING ########
                    # A position is kept only if it is not padding (attention_mask == 1)
                    # AND its token is not a delimiter (not in drop_ids): what is left are the residues
                    valid_mask = inputs["attention_mask"][idx].bool() & ~torch.isin(input_ids, drop_ids)

                    ## EXTRACT AND SAVE EMBEDDINGS ########
                    emb_pertok = token_embeddings[idx][valid_mask].detach().cpu().to(torch.float32).contiguous()

                    # Sanity check: there must be exactly one embedding per residue, otherwise
                    # per-residue labels would be misaligned (e.g. a tokenizer that splits or merges residues)
                    if emb_pertok.shape[0] != len(rec.seq):
                        print(f"WARNING: {protein_id}: {emb_pertok.shape[0]} embeddings for {len(rec.seq)} residues")

                    if writer is not None:
                        key = seq_key(rec.seq)
                        if writer.has(key):                     # duplicate sequence within the same FASTA: store the new ID only
                            writer.add_id(key, protein_id)
                        else:                                   # stores pertok/<key> and mean/<key>
                            writer.write(key, protein_id, emb_pertok.numpy(), seq_len=len(rec.seq))
                        continue                                # skip the legacy .pt saving

                    # (LEGACY) .pt files
                    for emb_type in args.emb_types:             # Looping over all the embedding types to save them

                        # output pytorch file preparation
                        pt_filename = f"{protein_id}_{emb_type}.pt"
                        out_path = os.path.join(args.opath, pt_filename)

                        if emb_type == "pertok":                # Saves the per_token embeddings
                            torch.save(emb_pertok, out_path)
                        else:                                   # applies the desired transformation and saves the embedding
                            processed_emb = EMBTYPES_TO_FUNC[emb_type](emb_pertok)
                            torch.save(processed_emb, out_path)

                print(
                    f"Processed batch {i // args.batch_size + 1} / "
                    f"{(len(records) + args.batch_size - 1) // args.batch_size}"
                )

    except BaseException:
        # Any interruption (error, Ctrl+C, SIGTERM): close the HDF5 file cleanly WITHOUT publishing it.
        # The partial <name>.h5.tmp is kept and the run can continue with --resume.
        if writer is not None:
            writer.abort()
            print(f"Interrupted: partial file kept at {writer.tmp}, rerun with --resume")
        raise                                           # re-raise so the error and the exit code are not hidden

    if writer is not None:
        writer.close()  # closes the file and renames <name>.h5.tmp to <name>.h5
        print(f"Embeddings saved in {writer.path}")
    print("Extraction completed")


if __name__ == "__main__":
    main()