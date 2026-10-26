#!/usr/bin/env python

import argparse
import re
import os
import torch
from transformers import AutoModel, AutoTokenizer, EsmcModel, T5EncoderModel
from Bio import SeqIO

from utils.pooling import avg_pooling

EMBTYPES_TO_FUNC = {
    "avgpool": avg_pooling,
}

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
        identifier = header

    # Replaces strange characters from the identifier for safe files saving
    return re.sub(r'[\\/*?:"<>|]', "_", identifier)
         




def load_model_and_tokenizer(model_name, device):
    print(f'Loading {model_name}...')
    tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)

    model_name = model_name.lower()

    if "t5" in model_name:
            model = T5EncoderModel.from_pretrained(
                model_name, 
                torch_dtype=torch.float16,
                output_hidden_states=True
                )

    elif 'esmc' in model_name:
        model = EsmcModel.from_pretrained(
            model_name,
            output_hidden_states=True
            )

    elif 'esm2' in model_name:
        model = AutoModel.from_pretrained(
            model_name, 
            output_hidden_states=True
            )

    else:   # Work in progress
        raise ValueError(f'{model_name} not supported. Exit...')

    model.to(device)
    model.eval()
    return tokenizer, model


def get_residue_token_positions(tokenizer, input_ids_1d, attention_mask_1d):
    """
    Returns the token positions that correspond to real residues,
    excluding special tokens and padding.
    """
    input_ids_list = input_ids_1d.tolist()
    attn_list = attention_mask_1d.tolist()
    special_mask = tokenizer.get_special_tokens_mask(
        input_ids_list,
        already_has_special_tokens=True,
    )
    positions = [
        i for i, (is_special, is_attn) in enumerate(zip(special_mask, attn_list))
        if is_special == 0 and is_attn == 1
    ]
    return positions


def args_parser():
    parser = argparse.ArgumentParser(
        description="Extracts Embeddings from a fasta file. \
        WARNING: Embedding .pt filenames do not report the LAYER information, \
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
        default="esm2_6m",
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
        help="Model ID in Hugging Face. Default = %(default)s",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=-1,
        help="Layer index to extract embeddings from (-1 for the last layer, 0 for embedding layer, 1+ for transformer layers). Default = %(default)s"
    )
    parser.add_argument(
        "--emb_types",
        type=str,
        nargs="+",
        default=['pertok'],
        choices=["pertok", "avgpool"],
        help='Types of embeddings returned. Default = %(default)s'
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help='Batch size. Default = %(default)s'
    )

    args = parser.parse_args()
    return args

def main():
    args = args_parser()
    model_name = PLMS_DICT[args.model_name]

    os.makedirs(args.opath, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer, model = load_model_and_tokenizer(model_name, device)

    records = list(SeqIO.parse(args.fasta, "fasta"))
    records.sort(key=lambda r: len(r.seq))
    print(f"Total sequences extracted: {len(records)}")

    with torch.no_grad():
        for i in range(0, len(records), args.batch_size):
            batch = records[i : i + args.batch_size]
            batch_ids = [r.id for r in batch]

            is_t5 = "t5" in model_name.lower()
            batch_seqs = [
                " ".join(list(re.sub(r"[UZOB]", "X", str(r.seq).upper())))
                if is_t5
                else str(r.seq)
                for r in batch
            ]

            inputs = tokenizer(batch_seqs, padding=True, return_tensors="pt").to(device)
            outputs = model(**inputs, output_hidden_states=True)

            token_embeddings = outputs.hidden_states[args.layer]

            special_ids = set(tokenizer.all_special_ids)    ###################################################################

            for idx, protein_id in enumerate(batch_ids):
                protein_id = id_cleaner(protein_id)

                # token positions corresponding to real residues
                input_ids = inputs["input_ids"][idx]
                attn_mask = inputs["attention_mask"][idx].bool()

                residue_mask = torch.tensor(
                    [(tok.item() not in special_ids) for tok in input_ids],
                    device=input_ids.device
                )

                valid_mask = attn_mask & residue_mask
                emb_pertok = token_embeddings[idx][valid_mask].detach().cpu().to(torch.float32).contiguous()

                for emb_type in args.emb_types:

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

    print("Extraction completed")


if __name__ == "__main__":
    main()