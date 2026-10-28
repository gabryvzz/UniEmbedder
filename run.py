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

def check_layer(layer: int, model_name: str) -> int:

    """Checks layer consistency and returns the normalized layer index."""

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
    #### DATA PREPARATION ######
    args = args_parser()                                            # Arguments extraction
    device = "cuda" if torch.cuda.is_available() else "cpu"         # GPU/CPU procedures
    print(f"Device: {device}")

    #### WORK IN PROGRESS #####
    if args.model_name == "esm2_15b":
        raise ValueError(f"ESM2_15B is not supported yet.")
    ###########################

    check_layer(int(args.layer), args.model_name)                   # Ensures coherence embedding extraction of the related plm

    model_name: str = PLMS_DICT[args.model_name]["name"]            # Extracs the HugingFace model name from the PLM_DICT

    os.makedirs(args.opath, exist_ok=True)                          # Creates the output directory is it does not exist already                     

    tokenizer, model = load_model_and_tokenizer(model_name, device) # Returns HuggingFace tokenizer and plm 

    # Use Biopython to parse FASTA file and extract sequences
    records: list = list(SeqIO.parse(args.fasta, "fasta"))
    # sort the sequences by length; this will help with memory burden after padding
    records.sort(key=lambda r: len(r.seq))

    print(f"Total sequences extracted: {len(records)}")

    #### EXTRACTION PROCEDURE ######
    with torch.no_grad():   # Inference mode
        for i in range(0, len(records), args.batch_size):           # Loops over the sequences, one batch at a time
            batch = records[i : i + args.batch_size]                # extracts the entries of the batch
            batch_ids = [r.id for r in batch]                       # extracts the identifiers of the batch

            is_t5: bool = "t5" in model_name.lower()                # variabe that checks if the model is a t5

            # Builds the list of sequences. t5 model is handled differently
            batch_seqs: list = [
                " ".join(list(re.sub(r"[UZOB]", "X", str(r.seq).upper())))
                if is_t5
                else str(r.seq)
                for r in batch
            ]

            # the sequences are parsed with the tokenizer adding padding
            inputs = tokenizer(batch_seqs, padding=True, return_tensors="pt").to(device)
            # extraxts the embeddings of every layer (output_hidden_states=True)
            outputs = model(**inputs, output_hidden_states=True)
            # extracts the desired embedding
            token_embeddings = outputs.hidden_states[args.layer] if int(args.layer) != -1 else outputs.last_hidden_state

            special_ids = set(tokenizer.all_special_ids)    # Save special_token ids

            for idx, protein_id in enumerate(batch_ids):    # looping over all the indexes and identifiers of the batch
                protein_id = id_cleaner(protein_id)         # cleans the identifier

                # token positions corresponding to real residues
                input_ids = inputs["input_ids"][idx]                # retrieves token id

                ## SPECIAL TOKENS AND PADDING HANDLING ########
                # this will take padded positions as skip positions (False) 
                attn_mask = inputs["attention_mask"][idx].bool()    
                # this will take special tokens (like <BOS>/<CLS> and <EOS>) as skip positions (False) 
                residue_mask = torch.tensor(
                    [(tok.item() not in special_ids) for tok in input_ids],
                    device=input_ids.device
                )
                # combine attn_mask and residue_mask to store as True only original aminoacidic residues
                valid_mask = attn_mask & residue_mask

                ## EXTRACT AND SAVE EMBEDDINGS ########
                # Embedding extraction (finally)
                emb_pertok = token_embeddings[idx][valid_mask].detach().cpu().to(torch.float32).contiguous()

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

    print("Extraction completed")


if __name__ == "__main__":
    main()