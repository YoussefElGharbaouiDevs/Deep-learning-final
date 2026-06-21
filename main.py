import argparse
from src.mlp.experiments import run_mlp_experiments
from src.cnn.experiments import run_cnn_experiments
from src.rnn.experiments import run_rnn_experiments

def main():
    parser = argparse.ArgumentParser(description="Deep Learning Architecture Study")
    parser.add_argument('--run', type=str, choices=['mlp', 'cnn', 'rnn', 'all'], required=True,
                        help="Which part of the project to run")

    args = parser.parse_args()

    if args.run in ['mlp', 'all']:
        print("="*60)
        print("PART I: MULTILAYER PERCEPTRON (MLP)")
        print("="*60)
        run_mlp_experiments()

    if args.run in ['cnn', 'all']:
        print("="*60)
        print("PART II: CONVOLUTIONAL NEURAL NETWORKS (CNN)")
        print("="*60)
        run_cnn_experiments()

    if args.run in ['rnn', 'all']:
        print("="*60)
        print("PART III: SEQUENCE MODELS (RNN / LSTM / GRU / SEQ2SEQ)")
        print("="*60)
        run_rnn_experiments()

if __name__ == "__main__":
    main()

