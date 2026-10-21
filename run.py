import argparse
import sys
import os
import tempfile
import torch
from transformers import AutoModel, AutoTokenizer
from Bio import SeqIO

# CHECKPOINT: vedi le ultime 3 chat circa con Gemini

def process_fasta_in_batches(fasta_path, batch_size=16):

    # Load the Sequences and sort them based on the length
    records = list(SeqIO.parse(fasta_path, "fasta"))
    records.sort(key=lambda r: len(r.seq))

    print(f"Total sequences extracted: {len(records)}")
    # Creates a batch generator
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]

        # Extraxts IDs and sequences
        batch_ids = [r.id for r in batch]
        batch_seqs = [str(r.seq) for r in batch]
        yield batch_ids, batch_seqs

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