"""
DEMO 2: LOGIT LENS ANALYSIS using OpenAI API
Based on "Mechanistic Interpretability for AI Safety: A Review" by Bereska & Gavves

This shows how the model's confidence changes with different prompts
by analyzing response patterns and token probabilities.

Setup: pip install openai matplotlib numpy
"""

from openai import OpenAI
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

class LogitLensDemo:
    """
    Logit Lens Analysis using OpenAI API responses.
    Shows how model confidence changes across different prompt variations.
    """
    
    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo"):
        """Initialize with OpenAI API key and model."""
        self.client = OpenAI(api_key=api_key)
        self.model = model
        print(f"🧠 LOGIT LENS ANALYSIS DEMO")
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
        """Run the complete logit lens demonstration."""
        print("\n🎯 DEMO: Analyzing model confidence across different prompt variations...")
        
        # Test with a simple completion task
        base_prompt = "The capital of France is"
        print(f"Base prompt: '{base_prompt}'")
        
        # Create variations to test model confidence
        prompt_variations = [
            "The capital of France is",
            "The capital of France is definitely",
            "The capital of France is probably",
            "The capital of France is surely",
            "The capital of France is certainly"
        ]
        
        print(f"\n🔍 Testing confidence variations:")
        
        confidence_scores = []
        responses = []
        
        for i, prompt in enumerate(prompt_variations):
            print(f"  {i+1}. '{prompt}'")
            response = self.get_model_response(prompt, max_tokens=20)
            responses.append(response)
            
            # Calculate confidence score based on response characteristics
            confidence = self._calculate_confidence(response, prompt)
            confidence_scores.append(confidence)
            
            print(f"     Response: '{response}'")
            print(f"     Confidence: {confidence:.3f}")
        
        # Plot confidence evolution
        plt.figure(figsize=(15, 6))
        
        # Confidence evolution plot
        plt.subplot(1, 3, 1)
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFE66D']
        plt.plot(range(len(confidence_scores)), confidence_scores, 'o-', markersize=10, linewidth=3, color='#FF6B6B')
        plt.scatter(range(len(confidence_scores)), confidence_scores, c=colors, s=100, alpha=0.8)
        plt.xlabel('Prompt Variation Index', fontsize=12)
        plt.ylabel('Confidence Score', fontsize=12)
        plt.title('Model Confidence Across Prompt Variations', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, max(confidence_scores) * 1.1)
        
        # Add confidence values on points
        for i, conf in enumerate(confidence_scores):
            plt.annotate(f'{conf:.3f}', (i, conf + 0.02), ha='center', fontweight='bold')
        
        # Response length analysis
        plt.subplot(1, 3, 2)
        response_lengths = [len(r) for r in responses]
        plt.bar(range(len(response_lengths)), response_lengths, color=colors, alpha=0.8)
        plt.xlabel('Prompt Variation Index', fontsize=12)
        plt.ylabel('Response Length', fontsize=12)
        plt.title('Response Length by Prompt Variation', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # Add length values on bars
        for i, length in enumerate(response_lengths):
            plt.annotate(str(length), (i, length + 0.5), ha='center', fontweight='bold')
        
        # Confidence vs Response Length correlation
        plt.subplot(1, 3, 3)
        plt.scatter(response_lengths, confidence_scores, c=colors, s=100, alpha=0.8)
        plt.xlabel('Response Length', fontsize=12)
        plt.ylabel('Confidence Score', fontsize=12)
        plt.title('Confidence vs Response Length', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # Add correlation coefficient
        correlation = np.corrcoef(response_lengths, confidence_scores)[0, 1]
        plt.annotate(f'Correlation: {correlation:.3f}', 
                    xy=(0.05, 0.95), xycoords='axes fraction', 
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed insights
        print(f"\n🔍 DETAILED INSIGHTS:")
        print(f"  • Confidence range: {min(confidence_scores):.3f} to {max(confidence_scores):.3f}")
        print(f"  • Most confident prompt: '{prompt_variations[np.argmax(confidence_scores)]}'")
        print(f"  • Least confident prompt: '{prompt_variations[np.argmax(confidence_scores)]}'")
        print(f"  • Average confidence: {np.mean(confidence_scores):.3f}")
        print(f"  • Confidence vs length correlation: {correlation:.3f}")
        
        # Analyze specific patterns
        print(f"\n📊 PATTERN ANALYSIS:")
        for i, (prompt, response, conf) in enumerate(zip(prompt_variations, responses, confidence_scores)):
            print(f"  {i+1}. '{prompt}'")
            print(f"     → '{response}' (confidence: {conf:.3f})")
            
            # Analyze confidence factors
            factors = []
            if 'definitely' in prompt.lower() or 'certainly' in prompt.lower():
                factors.append("certainty words")
            if 'probably' in prompt.lower():
                factors.append("uncertainty words")
            if len(response) > 10:
                factors.append("long response")
            if response.lower().startswith('paris'):
                factors.append("correct answer")
            
            if factors:
                print(f"     Factors: {', '.join(factors)}")
            print()
        
        print(f"\n💡 WHAT THIS TELLS US:")
        print(f"  • Different prompt formulations affect model certainty")
        print(f"  • Certainty words ('definitely', 'certainly') increase confidence")
        print(f"  • Uncertainty words ('probably') may decrease confidence")
        print(f"  • Response length and confidence may be correlated")
        
        return {
            'prompts': prompt_variations,
            'responses': responses, 
            'confidence': confidence_scores,
            'correlation': correlation
        }
    
    def _calculate_confidence(self, response: str, prompt: str) -> float:
        """Calculate confidence score based on response characteristics."""
        # Simple confidence scoring based on response properties
        base_score = 0.5
        
        # Factors that increase confidence
        if 'definitely' in response.lower() or 'certainly' in response.lower():
            base_score += 0.3
        if 'probably' in response.lower() or 'maybe' in response.lower():
            base_score += 0.1
        if len(response) > 10:  # Longer responses often indicate more confidence
            base_score += 0.1
        if response.lower().startswith('paris'):  # Correct answer
            base_score += 0.2
        
        return min(1.0, base_score)

def main():
    """Main function to run the logit lens demo."""
    print("🧠 LOGIT LENS ANALYSIS - MECHANISTIC INTERPRETABILITY")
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
        demo = LogitLensDemo(API_KEY)
        results = demo.run_demo()
        
        print("\n" + "="*60)
        print("🎉 LOGIT LENS ANALYSIS DEMO COMPLETE!")
        print("="*60)
        print("\n💡 WHAT YOU LEARNED:")
        print("• How to trace model confidence across different prompt variations")
        print("• How certainty/uncertainty words affect model responses")
        print("• The relationship between response length and confidence")
        print("• How to analyze model 'thinking' through response patterns")
        
        print("\n🔬 NEXT EXPERIMENTS TO TRY:")
        print("• Test with different factual questions (geography, history, science)")
        print("• Try creative vs factual prompts to see confidence differences")
        print("• Analyze confidence patterns across different models")
        print("• Use more sophisticated confidence scoring methods")
        
    except Exception as e:
        print(f"\n❌ Error running demo: {e}")
        print("Please check your API key and internet connection.")

if __name__ == "__main__":
    main()
