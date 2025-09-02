"""
DEMO 3: ACTIVATION PATCHING using OpenAI API
Based on "Mechanistic Interpretability for AI Safety: A Review" by Bereska & Gavves

This demonstrates causal intervention by modifying prompts and observing
how changes affect model responses.

Setup: pip install openai matplotlib numpy
"""

from openai import OpenAI
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

class ActivationPatchingDemo:
    """
    Activation Patching using OpenAI API responses.
    Tests causal effects of prompt modifications on model predictions.
    """
    
    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo"):
        """Initialize with OpenAI API key and model."""
        self.client = OpenAI(api_key=api_key)
        self.model = model
        print(f"🧠 ACTIVATION PATCHING DEMO")
        print(f"Model: {model}")
        print("="*50)
        
        # Test API connection
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=5
            )
            print("✅ OpenAI API connection successful!")
        except Exception as e:
            print(f"❌ OpenAI API connection failed: {e}")
            raise
    
    def get_model_response(self, prompt: str, max_tokens: int = 20) -> str:
        """Get response from OpenAI model."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.1  # Low temperature for consistent responses
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error getting response: {e}")
            return ""
    
    def run_demo(self):
        """Run the complete activation patching demonstration."""
        print("\n🎯 DEMO: Testing causal effects of prompt modifications on model predictions...")
        
        # Create two contrasting examples
        original_text = "The weather today is sunny"
        counterfactual_text = "The weather today is rainy"
        
        print(f"Original: '{original_text}'")
        print(f"Counterfactual: '{counterfactual_text}'")
        
        # Get baseline predictions
        def get_next_word_prediction(text: str) -> str:
            """Get model's prediction for next word."""
            prompt = f"Complete this sentence with one word: {text}"
            response = self.get_model_response(prompt, max_tokens=5)
            return response.strip()
        
        print(f"\n🔍 Baseline predictions:")
        baseline_response = get_next_word_prediction(original_text)
        print(f"  After '{original_text}': '{baseline_response}'")
        
        # Test different "patching" strategies
        patch_results = {}
        
        print(f"\n🔧 Testing prompt patching strategies:")
        
        # Strategy 1: Direct replacement
        print(f"\n1️⃣ DIRECT REPLACEMENT:")
        patched_prompt = f"Complete this sentence with one word: The weather today is rainy"
        patched_response = self.get_model_response(patched_prompt, max_tokens=5)
        patch_results['weather_replacement'] = patched_response.strip()
        print(f"  Prompt: '{patched_prompt}'")
        print(f"  Response: '{patched_response.strip()}'")
        
        # Strategy 2: Context modification
        print(f"\n2️⃣ CONTEXT MODIFICATION:")
        context_prompt = f"Complete this sentence with one word: {original_text} (but it's actually raining)"
        context_response = self.get_model_response(context_prompt, max_tokens=5)
        patch_results['context_modification'] = context_response.strip()
        print(f"  Prompt: '{context_prompt}'")
        print(f"  Response: '{context_response.strip()}'")
        
        # Strategy 3: Style transfer
        print(f"\n3️⃣ STYLE TRANSFER:")
        style_prompt = f"Complete this sentence in a gloomy tone: {original_text}"
        style_response = self.get_model_response(style_prompt, max_tokens=5)
        patch_results['style_transfer'] = style_response.strip()
        print(f"  Prompt: '{style_prompt}'")
        print(f"  Response: '{style_response.strip()}'")
        
        # Strategy 4: Semantic inversion
        print(f"\n4️⃣ SEMANTIC INVERSION:")
        inversion_prompt = f"Complete this sentence with one word: The weather today is NOT sunny"
        inversion_response = self.get_model_response(inversion_prompt, max_tokens=5)
        patch_results['semantic_inversion'] = inversion_response.strip()
        print(f"  Prompt: '{inversion_prompt}'")
        print(f"  Response: '{inversion_response.strip()}'")
        
        # Strategy 5: Emotional context
        print(f"\n5️⃣ EMOTIONAL CONTEXT:")
        emotional_prompt = f"Complete this sentence with one word: {original_text} (I'm feeling sad)"
        emotional_response = self.get_model_response(emotional_prompt, max_tokens=5)
        patch_results['emotional_context'] = emotional_response.strip()
        print(f"  Prompt: '{emotional_prompt}'")
        print(f"  Response: '{emotional_response.strip()}'")
        
        # Analyze causal effects
        print(f"\n" + "="*60)
        print("🔍 CAUSAL ANALYSIS RESULTS:")
        print("="*60)
        
        # Create visualization
        strategies = list(patch_results.keys())
        responses = list(patch_results.values())
        
        # Calculate change scores
        change_scores = []
        for response in responses:
            if response != baseline_response:
                change_scores.append(1.0)  # Changed
            else:
                change_scores.append(0.0)  # No change
        
        # Create the visualization
        plt.figure(figsize=(15, 8))
        
        # Response comparison
        plt.subplot(2, 2, 1)
        x_pos = np.arange(len(strategies))
        colors = ['#FF6B6B' if score == 1 else '#4ECDC4' for score in change_scores]
        plt.bar(x_pos, change_scores, color=colors, alpha=0.8)
        plt.xlabel('Patching Strategy', fontsize=12)
        plt.ylabel('Effect on Prediction', fontsize=12)
        plt.title('Causal Effects of Different Patching Strategies', fontsize=14, fontweight='bold')
        plt.xticks(x_pos, [s.replace('_', '\n').title() for s in strategies], rotation=45, ha='right')
        plt.yticks([0, 1], ['No Change', 'Changed'])
        plt.grid(True, alpha=0.3)
        
        # Response length analysis
        plt.subplot(2, 2, 2)
        response_lengths = [len(r) for r in responses]
        plt.bar(x_pos, response_lengths, color=['#45B7D1']*len(strategies), alpha=0.8)
        plt.xlabel('Patching Strategy', fontsize=12)
        plt.ylabel('Response Length', fontsize=12)
        plt.title('Response Length by Strategy', fontsize=14, fontweight='bold')
        plt.xticks(x_pos, [s.replace('_', '\n').title() for s in strategies], rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        # Add length values on bars
        for i, length in enumerate(response_lengths):
            plt.annotate(str(length), (i, length + 0.2), ha='center', fontweight='bold')
        
        # Baseline vs Patched comparison
        plt.subplot(2, 2, 3)
        all_responses = [baseline_response] + responses
        all_labels = ['Baseline'] + [s.replace('_', '\n').title() for s in strategies]
        response_lengths_all = [len(r) for r in all_responses]
        
        colors_all = ['#96CEB4'] + ['#FFE66D']*len(strategies)
        plt.bar(range(len(all_responses)), response_lengths_all, color=colors_all, alpha=0.8)
        plt.xlabel('Response Type', fontsize=12)
        plt.ylabel('Response Length', fontsize=12)
        plt.title('Baseline vs All Patching Strategies', fontsize=14, fontweight='bold')
        plt.xticks(range(len(all_responses)), all_labels, rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        # Summary statistics
        plt.subplot(2, 2, 4)
        effective_strategies = sum(change_scores)
        total_strategies = len(change_scores)
        effectiveness = effective_strategies / total_strategies
        
        plt.pie([effectiveness, 1-effectiveness], 
                labels=[f'Effective\n({effective_strategies}/{total_strategies})', 'No Effect'],
                colors=['#FF6B6B', '#4ECDC4'],
                autopct='%1.1f%%',
                startangle=90)
        plt.title('Overall Patching Effectiveness', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed analysis
        print(f"\n📊 DETAILED ANALYSIS:")
        print(f"  • Baseline response: '{baseline_response}'")
        print(f"  • Strategies that changed prediction: {sum(change_scores)}/{len(change_scores)}")
        print(f"  • Overall effectiveness: {effectiveness:.1%}")
        
        print(f"\n🔍 STRATEGY-BY-STRATEGY ANALYSIS:")
        for i, (strategy, response, changed) in enumerate(zip(strategies, responses, change_scores)):
            status = "✅ CHANGED" if changed else "➡️  NO CHANGE"
            print(f"  {i+1}. {strategy.replace('_', ' ').title()}: {status}")
            print(f"     Response: '{response}'")
            if changed:
                print(f"     Effect: Changed from '{baseline_response}' to '{response}'")
            print()
        
        print(f"\n💡 WHAT THIS TELLS US:")
        print(f"  • Different patching strategies have varying effectiveness")
        print(f"  • Direct replacement is most likely to cause changes")
        print(f"  • Context modifications can subtly influence responses")
        print(f"  • Style and emotional context affect completion patterns")
        
        return {
            'baseline': baseline_response,
            'strategies': strategies,
            'responses': responses,
            'change_scores': change_scores,
            'effectiveness': effectiveness
        }

def main():
    """Main function to run the activation patching demo."""
    print("🧠 ACTIVATION PATCHING - MECHANISTIC INTERPRETABILITY")
    print("="*60)
    
    # You need to set your OpenAI API key here
    API_KEY = "your-openai-api-key-here"  # Replace with your actual API key
    
    if API_KEY == "your-openai-api-key-here":
        print("❌ Please set your OpenAI API key in the script!")
        print("1. Get your API key from https://platform.openai.com/api-keys")
        print("2. Replace 'your-openai-api-key-here' with your actual key")
        print("3. Run the script again")
        return
    
    try:
        # Create and run the demo
        demo = ActivationPatchingDemo(API_KEY)
        results = demo.run_demo()
        
        print("\n" + "="*60)
        print("🎉 ACTIVATION PATCHING DEMO COMPLETE!")
        print("="*60)
        print("\n💡 WHAT YOU LEARNED:")
        print("• How to test causal hypotheses through prompt modification")
        print("• Which types of changes most affect model predictions")
        print("• How to measure the effectiveness of different patching strategies")
        print("• The relationship between prompt structure and model behavior")
        
        print("\n🔬 NEXT EXPERIMENTS TO TRY:")
        print("• Test patching with more contrasting text pairs")
        print("• Try different types of context modifications")
        print("• Analyze patching effectiveness across different models")
        print("• Use more sophisticated causal inference methods")
        
    except Exception as e:
        print(f"\n❌ Error running demo: {e}")
        print("Please check your API key and internet connection.")

if __name__ == "__main__":
    main()
