import json
import time
from graph import app

def run_eval(use_self_correction: bool, eval_file: str = "eval_set.json"):
    with open(eval_file, "r") as f:
        cases = json.load(f)

    correct = 0
    total = len(cases)
    
    mode_name = "Self-Correcting RAG" if use_self_correction else "Baseline RAG"
    print(f"\n{'='*40}")
    print(f" RUNNING: {mode_name}")
    print(f"{'='*40}")

    for case in cases:
        # If baseline, we set retry_count to 999 to instantly bypass the rewrite loop
        start_time = time.time()
        
        result = app.invoke({
            "question": case["question"],
            "original_question": case["question"],
            "retry_count": 0 if use_self_correction else 999, 
        })
        
        answer = result["generation"].lower()
        expected = case["expected"].lower()
        
        # Check if the expected keyword is in the answer
        is_correct = expected in answer
        if is_correct:
            correct += 1
            print(f"✓ {case['question'][:55]}...")
        else:
            print(f"✗ {case['question'][:55]}...")
            print(f"   Expected to find: '{expected}'")
            print(f"   Actual answer:    '{answer[:100]}...'")
            
        # Tiny sleep to avoid hitting Groq's free tier rate limits
        time.sleep(1)

    accuracy = (correct / total) * 100
    print(f"\n[{mode_name}] SCORE: {correct}/{total} = {accuracy:.1f}%")
    return correct, total

if __name__ == "__main__":
    print("Starting evaluation... This will make about 30 API calls and might take a minute.")
    
    # 1. Run Baseline (No correction)
    baseline_correct, total = run_eval(use_self_correction=False)
    
    # 2. Run Self-Correcting
    sc_correct, total = run_eval(use_self_correction=True)
    
    # 3. Print the final resume numbers
    print("\n" + "#"*40)
    print(" FINAL RESULTS")
    print("#"*40)
    print(f"Baseline RAG:         {baseline_correct}/{total} ({(baseline_correct/total)*100:.1f}%)")
    print(f"Self-Correcting RAG:  {sc_correct}/{total} ({(sc_correct/total)*100:.1f}%)")
    print("#"*40)