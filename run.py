import argparse
import sys
import os
import tempfile
import torch
from transformers import AutoModel, AutoTokenizer, EsmcModel
from Bio import SeqIO


def load_model_and_tokenizer(model_name, device):
    print(f'Loading {model_name}...')
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if 'esmc' in model_name:
        model = EsmcModel.from_pretrained(model_name)
    elif 'esm2' in model_name:
        model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
    else:   # Work in progress
        return ValueError(f'{model_name} not supported. Exit...')

    model.to(device)
    model.eval()
    return tokenizer, model

def process_fasta_in_batches(fasta_path, batch_size=16):

    # Load the Sequences and sort them based on the length
    records = list(SeqIO.parse(fasta_path, "fasta"))
    records.sort(key=lambda r: len(r.seq))

    # Creates a batch generator
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]

        # Extraxts IDs and sequences
        batch_ids = [r.id for r in batch]
        batch_seqs = [str(r.seq) for r in batch]
        yield batch_ids, batch_seqs


def args_parser():
    parser = argparse.ArgumentParser(
        description="Extracts Embeddings from a fasta file"
    )
    parser.add_argument(
        "--fasta", required=True, help="Path to the FASTA file"
    )
    parser.add_argument(
        "--output_dir", required=True, help="Directory for embeddings storage"
    )
    parser.add_argument(
        "--model_name",
        default="facebook/esm2_t6_8M_UR50D",
        choices=['facebook/esm2_t6_8M_UR50D', 'biohub/ESMC-300M'],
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

    # Creates the embeddings dir and set the device
    os.makedirs(args.output_dir, exist_ok=True)                 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f'Device: {device}')

    # Load the model
    # The tokenizer of the model is needed to map every residue in the numeric ID of the model's vocabulary, and adds BOS and EOS  
    tokenizer, model = load_model_and_tokenizer(args.model_name, device)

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

            # CHECKPOINT: save the embeddings


    ...


if __name__ == "__main__":

    #TEST
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # facebook/esm2_t6_8M_UR50D
    model_id = 'biohub/ESMC-300M'

    with tempfile.TemporaryDirectory() as tmp_dir:
        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=tmp_dir)
        model = AutoModel.from_pretrained(
            model_id, cache_dir=tmp_dir, output_hidden_states=True
        )
        model.to(device)
        model.eval()

        # 2. VEDI I FILE SCARICATI NELLA CARTELLA TEMPORANEA
        print("\nFile presenti nella cartella temporanea prima della cancellazione:")
        print(os.listdir(tmp_dir))

        # 3. VERIFICA CHE IL MODELLO FUNZIONI (Test rapido)
        print("\nEsecuzione di un test rapido di inferenza...")
        dummy_seq = "ACDEFGHIKLMNPQRSTVWY"

        inputs = tokenizer(dummy_seq, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
    
        # Mostra la forma (shape) dell'embedding prodotto dall'ultimo layer nascosto
        print(f"Shape degli embedding ottenuti: {outputs.last_hidden_state.shape}")
        print(f"embedding primo residuo: {outputs.last_hidden_state[0][1]}")
        print("Modello caricato e testato con successo!")

# Fuori dal blocco 'with', la cartella temporanea viene eliminata automaticamente
print("\nBlocco terminato: la cartella temporanea è stata pulita.")

#    for ids, seqs in process_fasta_in_batches(sys.argv[1], 5):
#        print(len(ids), len(seqs), len(seqs[-1]))

# Esempio di utilizzo:
# for ids, seqs in process_fasta_in_batches("tuo_file.fasta", batch_size=16):
#     print(f"Processando batch di {len(seqs)} sequenze (lunghezza max: {len(seqs[-1])})")
#     # Qui inserisci il codice per passare 'seqs' al tuo Protein Language Model