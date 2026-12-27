# Autoregressive Text Generation

A character-level autoregressive text generation project using Vanilla RNN, GRU, and LSTM neural network architectures implemented with PyTorch.

The project trains recurrent neural networks to predict the next character based on a fixed-length sequence of previous characters. It compares three architectures using two different sequence lengths: 32 and 64 characters.

## Project Overview

The main objectives are:

- Build a character-level language modeling dataset.
- Implement sliding-window sequences with lengths of 32 and 64.
- Implement Vanilla RNN, GRU, and LSTM architectures.
- Train and evaluate all six model configurations.
- Generate text autoregressively from a user-provided seed.
- Compare model performance using validation loss and accuracy.

## Dataset

The dataset is based exclusively on the first two chapters of *Harry Potter and the Chamber of Secrets* by J. K. Rowling.

The preprocessing pipeline extracts the first two chapters and constructs a character vocabulary.

### Dataset Statistics

| Property | Value |
|---|---:|
| Total characters | 31,262 |
| Vocabulary size | 73 |
| Training split | 80% |
| Validation split | 20% |
| Training characters | 25,009 |
| Validation characters | 6,253 |
| Sequence lengths | 32, 64 |
| Sliding window step | 1 |

A sliding-window approach is used to create input-target pairs.

For each sample:

- **X:** A sequence of 32 or 64 characters.
- **y:** The next character immediately following that sequence.

The training and validation split is performed before creating sliding windows to prevent overlapping sequences from crossing the split boundary.

### Dataset Sample Counts

| Sequence Length | Training Samples | Validation Samples |
|---|---:|---:|
| 32 | 24,977 | 6,221 |
| 64 | 24,945 | 6,189 |

### Dataset Availability

The original book and extracted text are not included in this repository.

Due to copyright considerations, users must provide their own local copy of the source text.

Expected source file:

```text
data/raw/J. K. Rowling - Harry Potter 2 - The Chamber Of Secrets.txt
```

The preprocessing script generates:

```text
data/processed/first_two_chapters.txt
```

## Model Architectures

Three recurrent neural network architectures are implemented:

- **Vanilla RNN:** A basic recurrent neural network.
- **GRU:** A gated recurrent unit network.
- **LSTM:** A long short-term memory network.

### Model Configuration

| Parameter | Value |
|---|---:|
| Embedding Dimension | 64 |
| Hidden Size | 128 |
| Number of Layers | 1 |
| Dropout | 0.0 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Cross Entropy |
| Epochs | 10 |
| Batch Size | 64 |
| Random Seed | 42 |

Each architecture is trained separately with both sequence lengths, resulting in six experiments.

## Project Structure

```text
Autoregressive-Text-Generation/
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- notebooks/
|
|-- outputs/
|   |-- models/
|   |-- generated_texts/
|   |-- plots/
|
|-- reports/
|
|-- src/
|   |-- models/
|   |   |-- __init__.py
|   |   |-- rnn.py
|   |   |-- gru.py
|   |   |-- lstm.py
|   |
|   |-- inspect_book.py
|   |-- extract_chapters.py
|   |-- build_vocabulary.py
|   |-- build_dataset.py
|   |-- dataset.py
|   |-- train.py
|   |-- generate.py
|   |-- plot_results.py
|   |-- test_rnn.py
|   |-- test_gru.py
|   |-- test_lstm.py
|   |-- test_generate.py
|
|-- .gitignore
|-- pyproject.toml
|-- requirements.txt
|-- README.md
```

## Installation

Python 3.10 or later is recommended.

### 1. Clone the Repository

```bash
git clone https://github.com/Armin-Sehatzadeh/Autoregressive-Text-Generation.git
cd Autoregressive-Text-Generation
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 3. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

## Usage

### 1. Inspect the Book

Inspect chapter headings and their locations:

```powershell
python .\src\inspect_book.py
```

### 2. Extract the First Two Chapters

After placing the source book in `data/raw/`, run:

```powershell
python .\src\extract_chapters.py
```

The extracted text will be saved in `data/processed/`.

### 3. Build the Vocabulary

```powershell
python .\src\build_vocabulary.py
```

### 4. Build the Dataset

```powershell
python .\src\build_dataset.py
```

This creates and displays the sliding-window dataset statistics for sequence lengths 32 and 64.

### 5. Train the Models

Run all six experiments:

```powershell
python .\src\train.py
```

The trained model checkpoints are saved in:

```text
outputs/models/
```

### 6. Generate Text

Example using GRU with a sequence length of 32:

```powershell
python .\src\generate.py --model GRU --sequence-length 32 --seed "Harry was sitting by the window." --num-chars 200
```

Example using LSTM with a sequence length of 64:

```powershell
python .\src\generate.py --model LSTM --sequence-length 64 --seed "Harry was sitting by the window. He had never seen anything here" --num-chars 200
```

The seed length must match the selected sequence length.

The `--num-chars` argument specifies the number of newly generated characters, excluding the initial seed.

Generated text is saved in:

```text
outputs/generated_texts/
```

### 7. Plot Results

After training, generate the comparison plots:

```powershell
python .\src\plot_results.py
```

The plots are saved in:

```text
outputs/plots/
```

## Experimental Results

The following table summarizes the results of the six experiments.

| Model | Sequence Length | Best Validation Loss | Validation Accuracy (Epoch 10) |
|---|---:|---:|---:|
| RNN | 32 | 1.9281 | 46.39% |
| GRU | 32 | **1.8641** | **47.42%** |
| LSTM | 32 | 1.8915 | 46.47% |
| RNN | 64 | 1.9243 | 45.76% |
| GRU | 64 | 1.8677 | 47.37% |
| LSTM | 64 | 1.8950 | 45.87% |

**Note:** Best Validation Loss represents the minimum validation loss recorded during training. Validation Accuracy represents the accuracy at the final epoch (epoch 10). These metrics may correspond to different epochs.

### Validation Loss Comparison

![Validation Loss Comparison](outputs/plots/validation_loss_comparison.png)

### Validation Accuracy Comparison

![Validation Accuracy Comparison](outputs/plots/validation_accuracy_comparison.png)

### Results Analysis

- GRU achieved the lowest validation loss with a sequence length of 32.
- GRU also achieved the highest final validation accuracy.
- Increasing the sequence length from 32 to 64 did not improve the final accuracy in these experiments.
- GRU performed slightly better than Vanilla RNN and LSTM in this particular setup.
- The difference between sequence lengths 32 and 64 was relatively small for the GRU architecture.

## Testing

The project includes tests for model output shapes and text generation behavior.

Run all tests:

```powershell
python -m unittest discover -s src -v
```

Run code quality checks:

```powershell
ruff check .
```

## Limitations

- The dataset is relatively small because it uses only two chapters.
- Character-level prediction requires learning spelling, spaces, and punctuation independently.
- All models were trained for only 10 epochs.
- Generated text may contain incorrect words and grammatical structures.
- Results may vary depending on hardware and execution environment.

## Technologies

- Python
- PyTorch
- NumPy
- Matplotlib
- Ruff

## License and Copyright

This project was developed for educational and academic purposes.

The original copyrighted book and its extracted text are intentionally excluded from the repository. All dataset preprocessing is performed locally by the user.
