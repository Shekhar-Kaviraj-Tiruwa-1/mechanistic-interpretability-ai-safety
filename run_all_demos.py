"""
MASTER SCRIPT: Run All Mechanistic Interpretability Demos
Based on "Mechanistic Interpretability for AI Safety: A Review" by Bereska & Gavves

This script runs all 4 demos sequentially:
1. Activation Probing
2. Logit Lens Analysis  
3. Activation Patching
4. Circuit Analysis

Setup: pip install openai matplotlib scikit-learn numpy
"""

import os
import sys
import time
from typing import List, Dict

def run_demo(demo_name: str, script_path: str):
    """Run a specific demo script."""
    print(f"\n" + "="*80)
    print(f"🚀 RUNNING: {demo_name}")
    print("="*80)
    
    try:
        # Import and run the demo
        if demo_name == "Activation Probing":
            from importlib import import_module
            spec = import_module.util.spec_from_file_location("demo", script_path)
            demo_module = import_module.util.module_from_spec(spec)
            spec.loader.exec_module(demo_module)
            
            # Run the demo
            demo_module.main()
            
        else:
            # For other demos, use exec
            with open(script_path, 'r') as f:
                code = f.read()
            exec(code)
            
        print(f"\n✅ {demo_name} completed successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error running {demo_name}: {e}")
        return False

def main():
    """Main function to run all demos."""
    print("🧠 MECHANISTIC INTERPRETABILITY - COMPLETE DEMO SUITE")
    print("="*80)
    print("Based on research by Bereska & Gavves")
    print("="*80)
    
    # Define all demos
    demos = [
        {
            "name": "Activation Probing",
            "script": "01_activation_probing.py",
            "description": "Tests if the model learns to distinguish concepts in its responses"
        },
        {
            "name": "Logit Lens Analysis", 
            "script": "02_logit_lens.py",
            "description": "Analyzes model confidence across different prompt variations"
        },
        {
            "name": "Activation Patching",
            "script": "03_activation_patching.py", 
            "description": "Tests causal effects of prompt modifications on predictions"
        },
        {
            "name": "Circuit Analysis",
            "script": "04_circuit_analysis.py",
            "description": "Identifies which prompt components are critical for tasks"
        }
    ]
    
    # Check if all demo files exist
    missing_files = []
    for demo in demos:
        if not os.path.exists(demo["script"]):
            missing_files.append(demo["script"])
    
    if missing_files:
        print(f"❌ Missing demo files: {', '.join(missing_files)}")
        print("Please ensure all demo files are in the current directory.")
        return
    
    # Show demo overview
    print(f"\n📋 DEMO OVERVIEW:")
    for i, demo in enumerate(demos, 1):
        print(f"  {i}. {demo['name']}")
        print(f"     {demo['description']}")
        print(f"     File: {demo['script']}")
        print()
    
    # Ask user which demos to run
    print("🎯 CHOOSE DEMOS TO RUN:")
    print("  • Enter 'all' to run all demos")
    print("  • Enter demo numbers (e.g., '1,3,4') to run specific demos")
    print("  • Enter 'q' to quit")
    
    while True:
        choice = input("\nYour choice: ").strip().lower()
        
        if choice == 'q':
            print("👋 Goodbye!")
            return
        elif choice == 'all':
            selected_demos = demos
            break
        elif ',' in choice:
            try:
                indices = [int(x.strip()) - 1 for x in choice.split(',')]
                selected_demos = [demos[i] for i in indices if 0 <= i < len(demos)]
                if not selected_demos:
                    print("❌ Invalid demo numbers. Please try again.")
                    continue
                break
            except ValueError:
                print("❌ Invalid format. Please enter numbers separated by commas.")
                continue
        else:
            try:
                index = int(choice) - 1
                if 0 <= index < len(demos):
                    selected_demos = [demos[index]]
                    break
                else:
                    print("❌ Invalid demo number. Please try again.")
                    continue
            except ValueError:
                print("❌ Invalid input. Please try again.")
                continue
    
    # Run selected demos
    print(f"\n🎬 RUNNING {len(selected_demos)} DEMO(S)...")
    
    results = {}
    start_time = time.time()
    
    for i, demo in enumerate(selected_demos, 1):
        print(f"\n📊 Progress: {i}/{len(selected_demos)}")
        
        demo_start = time.time()
        success = run_demo(demo["name"], demo["script"])
        demo_time = time.time() - demo_start
        
        results[demo["name"]] = {
            "success": success,
            "time": demo_time
        }
        
        # Add delay between demos
        if i < len(selected_demos):
            print(f"\n⏳ Waiting 3 seconds before next demo...")
            time.sleep(3)
    
    total_time = time.time() - start_time
    
    # Print summary
    print(f"\n" + "="*80)
    print("📊 DEMO EXECUTION SUMMARY")
    print("="*80)
    
    successful = sum(1 for r in results.values() if r["success"])
    total = len(results)
    
    print(f"Total demos run: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {total - successful}")
    print(f"Total execution time: {total_time:.1f} seconds")
    
    print(f"\n📋 INDIVIDUAL RESULTS:")
    for demo_name, result in results.items():
        status = "✅ SUCCESS" if result["success"] else "❌ FAILED"
        print(f"  {demo_name}: {status} ({result['time']:.1f}s)")
    
    if successful == total:
        print(f"\n🎉 ALL DEMOS COMPLETED SUCCESSFULLY!")
        print("You've now experienced all 4 key mechanistic interpretability methods!")
    else:
        print(f"\n⚠️  {total - successful} DEMO(S) FAILED")
        print("Check the error messages above for troubleshooting.")
    
    print(f"\n💡 NEXT STEPS:")
    print("  • Review the visualizations and insights from each demo")
    print("  • Modify the demo parameters to experiment further")
    print("  • Try different prompts and test cases")
    print("  • Apply these methods to your own interpretability research")
    
    print(f"\n🔬 RESEARCH APPLICATIONS:")
    print("  • Model safety evaluation")
    print("  • Bias detection and mitigation")
    print("  • Understanding model reasoning")
    print("  • Improving model robustness")

if __name__ == "__main__":
    main()
