import argparse
import os
import torch
from turbodiffusion import TurboModel, Distiller

def train(args):
    print(f"Loading teacher model from: {args.teacher_model_path}")
    # Load the base Wan2.1 model
    teacher_model = torch.load(args.teacher_model_path)
    
    # Initialize TurboModel with SLA and W8A8 config
    student_model = TurboModel(
        base_model=teacher_model,
        use_sla=True,
        quantization="W8A8"
    )
    
    # Setup rCM Distiller
    distiller = Distiller(
        teacher=teacher_model,
        student=student_model,
        learning_rate=args.lr,
        steps=args.distill_steps
    )
    
    print("Starting rCM Distillation...")
    distiller.train()
    
    # Save optimized weights to GCS
    save_path = os.path.join(args.output_dir, "turbo_model_final.pt")
    torch.save(student_model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-model-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--distill-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()
    train(args)
