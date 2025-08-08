#!/usr/bin/env python3

from opcm_bert_fusion import OPCMForBERT


def main():
    merger = OPCMForBERT(alpha=0.9, save_dir="checkpoints/opcm_merged")

    model_paths = [
        "yoshitomo-matsubara/bert-base-uncased-cola",
        "yoshitomo-matsubara/bert-base-uncased-sst2",
        "yoshitomo-matsubara/bert-base-uncased-mrpc",
        "yoshitomo-matsubara/bert-base-uncased-qqp",
        "yoshitomo-matsubara/bert-base-uncased-mnli",
        "yoshitomo-matsubara/bert-base-uncased-qnli",
        "yoshitomo-matsubara/bert-base-uncased-rte",
        "yoshitomo-matsubara/bert-base-uncased-stsb",
        "textattack/bert-base-uncased-WNLI",
    ]

    merged_path = merger.run(
        model_paths=model_paths, pretrained_path="bert-base-uncased"
    )

    print(f"\n🎉 OPCM fusion complete!")
    print(f"📁 Merged model available at: {merged_path}")
    print(f"🔧 Use this model for evaluation or further training.")


if __name__ == "__main__":
    main()
