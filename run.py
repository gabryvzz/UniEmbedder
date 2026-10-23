import argparse
import re
import os
import torch
from transformers import AutoModel, AutoTokenizer, EsmcModel, T5EncoderModel
from Bio import SeqIO

PLMS_DICT = {
    # Rostlab models
    "prott5":    "Rostlab/prot_t5_xl_uniref50",
    # ESM2 models
    "esm2_6m":   "facebook/esm2_t6_8M_UR50D",
    "esm2_650m": "facebook/esm2_t33_650M_UR50D",
    "esm2_3b":   "facebook/esm2_t36_3B_UR50D",
    "esm2_15b":  "facebook/esm2_t48_15B_UR50D",
    # ESMC (Cambrian) Models
    "esmc_300m": "biohub/ESMC-300M",
    "esmc_600m": "biohub/ESMC-600M",
    "esmc_6b":   "biohub/ESMC-6B",

}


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
        identifier = header[1:]

    # Replaces strange characters from the identifier for safe files saving
    return re.sub(r'[\\/*?:"<>|]', "_", identifier)
         




def load_model_and_tokenizer(model_name, device):
    print(f'Loading {model_name}...')
    tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)

    model_name = model_name.lower()

    if "t5" in model_name:
            model = T5EncoderModel.from_pretrained(model_name, torch_dtype=torch.float16)
    elif 'esmc' in model_name:
        model = EsmcModel.from_pretrained(model_name)
    elif 'esm2' in model_name:
        model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
    else:   # Work in progress
        raise ValueError(f'{model_name} not supported. Exit...')

    model.to(device)
    model.eval()
    return tokenizer, model

def args_parser():
    parser = argparse.ArgumentParser(
        description="Extracts Embeddings from a fasta file"
    )
    parser.add_argument(
        "--fasta", required=True, help="Path to the FASTA file"
    )
    parser.add_argument(
        "--opath", required=True, help="Directory for embeddings storage"
    )
    parser.add_argument(
        "--model_name",
        default="facebook/esm2_t6_8M_UR50D",
        choices=[
             'prott5',

            'esm2_6m',
            'esm2_650m',
            'esm2_3b',
            'esm2_15b',

            'esmc_300m',
            'esmc_600m',
            'esmc_6b',
            ],
        help="Model ID in Hugging Face",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help='Batch size'
    )

    args = parser.parse_args()
    return args

def main():
    args = args_parser()

    model_name = PLMS_DICT[args.model_name]

    # Creates the embeddings dir and set the device
    os.makedirs(args.opath, exist_ok=True)                 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f'Device: {device}')

    # Load the model
    # The tokenizer of the model is needed to map every residue in the numeric ID of the model's vocabulary, and adds BOS and EOS  
    tokenizer, model = load_model_and_tokenizer(model_name, device)

    # Read and sort the sequences of the FASTA file
    records = list(SeqIO.parse(args.fasta, "fasta"))
    records.sort(key=lambda r: len(r.seq))
    print(f"Total sequences extracted: {len(records)}")

    # Batch elaboration
    with torch.no_grad():
        for i in range(0, len(records), args.batch_size):
            batch = records[i: i + args.batch_size]
            batch_ids = [r.id for r in batch]
            batch_seqs = [str(r.seq) for r in batch]

            if "t5" in model_name.lower():  # For T5 models the sequences need additonal parsing
                batch_seqs = [
                                " ".join(list(re.sub(r"[UZOB]", "X", str(r.seq).upper())))
                                if "t5" in model_name.lower()
                                else str(r.seq)
                                for r in batch
                            ]

            # Tokenize and adapt the padding to the current batch
            inputs = tokenizer(batch_seqs, padding=True, return_tensors='pt').to(device)

            # take the outputs
            outputs = model(**inputs)

            # Extract the embeddings of the last layers
            # Future versions: allow flexibility on the extractin layer
            if hasattr(outputs, "last_hidden_state"):
                    hidden_states = outputs.last_hidden_state
            else:
                    hidden_states = outputs[0]

            # Save embeddings
            for idx, protein_id in enumerate(batch_ids):

                protein_id = id_cleaner(protein_id)

                seq_len = len(batch_seqs[idx])

                # Remove padding and special tokens
                protein_embedding = (hidden_states[idx, 1 : seq_len + 1]).detach().cpu()

                out_path = os.path.join(args.opath, f"{protein_id}.pt")

                torch.save(protein_embedding, out_path)

            print(
                f"Processed batch {i // args.batch_size + 1} /"
                f" {(len(records) + args.batch_size - 1) // args.batch_size}"
            )
    print('Extraction completed')


if __name__ == "__main__":
    main()