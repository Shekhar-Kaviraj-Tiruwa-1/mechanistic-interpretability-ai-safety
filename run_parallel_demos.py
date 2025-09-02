"""
PARALLEL EXECUTION: Run All Mechanistic Interpretability Demos Simultaneously
Based on "Mechanistic Interpretability for AI Safety: A Review" by Bereska & Gavves

This script runs all 4 demos in parallel for maximum efficiency:
1. Activation Probing
2. Logit Lens Analysis  
3. Activation Patching
4. Circuit Analysis

Setup: pip install openai matplotlib scikit-learn numpy
"""

import os
import sys
import time
import multiprocessing as mp
from multiprocessing import Process, Queue
import subprocess
from typing import List, Dict
import signal

def run_demo_process(demo_name: str, script_path: str, result_queue: Queue):
    """Run a demo in a separate process and return results."""
    try:
        print(f"🚀 Starting {demo_name} in process {os.getpid()}")
        
        # Run the demo script as a subprocess
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout per demo
        )
        
        if result.returncode == 0:
            print(f"✅ {demo_name} completed successfully!")
            result_queue.put({
                'name': demo_name,
                'success': True,
                'output': result.stdout,
                'error': result.stderr,
                'returncode': result.returncode
            })
        else:
            print(f"❌ {demo_name} failed with return code {result.returncode}")
            result_queue.put({
                'name': demo_name,
                'success': False,
                'output': result.stdout,
                'error': result.stderr,
                'returncode': result.returncode
            })
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {demo_name} timed out after 5 minutes")
        result_queue.put({
            'name': demo_name,
            'success': False,
            'output': '',
            'error': 'Timeout after 5 minutes',
            'returncode': -1
        })
    except Exception as e:
        print(f"💥 {demo_name} crashed: {e}")
        result_queue.put({
            'name': demo_name,
            'success': False,
            'output': '',
            'error': str(e),
            'returncode': -1
        })

def main():
    """Main function to run all demos in parallel."""
    print("🧠 MECHANISTIC INTERPRETABILITY - PARALLEL DEMO EXECUTION")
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
    
    print("🎯 RUNNING ALL DEMOS IN PARALLEL...")
    print("This will execute all 4 demos simultaneously for maximum efficiency!")
    print("\n⏳ Starting parallel execution...")
    
    # Create a queue to collect results
    result_queue = Queue()
    
    # Start all demos in parallel
    processes = []
    start_time = time.time()
    
    for demo in demos:
        process = Process(
            target=run_demo_process,
            args=(demo["name"], demo["script"], result_queue)
        )
        processes.append(process)
        process.start()
        print(f"🚀 Started {demo['name']} (PID: {process.pid})")
    
    print(f"\n📊 All {len(processes)} demos started successfully!")
    print("⏳ Waiting for completion...")
    
    # Wait for all processes to complete
    for i, process in enumerate(processes):
        process.join()
        print(f"📋 Process {i+1}/{len(processes)} completed")
    
    # Collect all results
    results = []
    while not result_queue.empty():
        results.append(result_queue.get())
    
    total_time = time.time() - start_time
    
    # Print comprehensive results
    print(f"\n" + "="*80)
    print("📊 PARALLEL EXECUTION RESULTS")
    print("="*80)
    
    successful = sum(1 for r in results if r["success"])
    total = len(results)
    
    print(f"Total demos run: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {total - successful}")
    print(f"Total execution time: {total_time:.1f} seconds")
    print(f"Parallel efficiency: {total_time/len(demos):.1f}s average per demo")
    
    print(f"\n📋 DETAILED RESULTS:")
    for result in results:
        status = "✅ SUCCESS" if result["success"] else "❌ FAILED"
        print(f"\n🔍 {result['name']}: {status}")
        
        if result["success"]:
            print(f"  Output preview: {result['output'][:200]}...")
        else:
            print(f"  Error: {result['error']}")
            print(f"  Return code: {result['returncode']}")
    
    # Overall summary
    if successful == total:
        print(f"\n🎉 ALL DEMOS COMPLETED SUCCESSFULLY IN PARALLEL!")
        print("You've now experienced all 4 key mechanistic interpretability methods simultaneously!")
    else:
        print(f"\n⚠️  {total - successful} DEMO(S) FAILED")
        print("Check the error messages above for troubleshooting.")
    
    print(f"\n💡 PARALLEL EXECUTION BENEFITS:")
    print(f"  • Time saved: ~{((len(demos) - 1) * 60):.0f} seconds compared to sequential execution")
    print(f"  • All demos run simultaneously")
    print(f"  • Maximum efficiency for batch processing")
    
    print(f"\n🔬 NEXT STEPS:")
    print("  • Review the visualizations and insights from each demo")
    print("  • Modify the demo parameters to experiment further")
    print("  • Try different prompts and test cases")
    print("  • Apply these methods to your own interpretability research")
    
    print(f"\n🧠 RESEARCH APPLICATIONS:")
    print("  • Model safety evaluation")
    print("  • Bias detection and mitigation")
    print("  • Understanding model reasoning")
    print("  • Improving model robustness")

if __name__ == "__main__":
    # Set multiprocessing start method for macOS compatibility
    if sys.platform == "darwin":  # macOS
        mp.set_start_method('spawn', force=True)
    
    main()

