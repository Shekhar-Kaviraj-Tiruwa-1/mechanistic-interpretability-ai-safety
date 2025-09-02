"""
DEMO 1: ACTIVATION PROBING using OpenAI API
Based on "Mechanistic Interpretability for AI Safety: A Review" by Bereska & Gavves

This demonstrates probing by analyzing model responses to different inputs
and measuring how well we can predict sentiment from the responses.

Setup: pip install openai matplotlib scikit-learn numpy
"""

from openai import OpenAI
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

class ActivationProbingDemo:
    """
    Activation Probing using OpenAI API responses.
    Tests if the model can distinguish positive vs negative sentiment.
    """
    
    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo"):
        """Initialize with OpenAI API key and model."""
        self.client = OpenAI(api_key=api_key)
        self.model = model
        print(f"🧠 ACTIVATION PROBING DEMO")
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
    
    def get_model_response(self, prompt: str, max_tokens: int = 10) -> str:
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
        """Run the complete activation probing demonstration."""
        print("\n🎯 DEMO: Testing if the model learns to distinguish positive vs negative sentiment")
        print("in its internal representations...")
        
        # Create simple sentiment dataset
        positive_texts = [
            "I love this amazing day",
            "This is wonderful and fantastic", 
            "Great job, excellent work",
            "Happy and joyful moments",
            "Beautiful sunny weather today"
        ]
        
        negative_texts = [
            "I hate this terrible situation",
            "This is awful and horrible",
            "Bad performance, terrible results", 
            "Sad and depressing times",
            "Ugly stormy weather today"
        ]
        
        # Combine datasets
        all_texts = positive_texts + negative_texts
        labels = [1] * len(positive_texts) + [0] * len(negative_texts)  # 1=positive, 0=negative
        
        print(f"\n📊 Dataset: {len(positive_texts)} positive + {len(negative_texts)} negative examples")
        
        # Analyze responses to create "activation-like" features
        print("\n🔍 Analyzing model responses to extract features...")
        
        response_features = []
        responses = []
        
        for i, text in enumerate(all_texts):
            print(f"  Processing {i+1}/{len(all_texts)}: '{text}'")
            
            # Get model's response to the text
            prompt = f"Complete this sentence with one word: {text}"
            response = self.get_model_response(prompt, max_tokens=10)
            responses.append(response)
            
            # Extract features from response (simulating activations)
            features = self._extract_response_features(response, text)
            response_features.append(features)
            
            print(f"    Response: '{response}'")
        
        # Convert to numpy array
        X = np.array(response_features)
        y = np.array(labels)
        
        # Simple train-test split
        train_idx = [0, 1, 3, 5, 6, 8]  # Mix of positive and negative
        test_idx = [2, 4, 7, 9]
        
        print(f"\n🔬 Training logistic regression probe...")
        
        # Train logistic regression probe
        probe = LogisticRegression(max_iter=1000)
        probe.fit(X[train_idx], y[train_idx])
        
        # Test accuracy
        train_acc = accuracy_score(y[train_idx], probe.predict(X[train_idx]))
        test_acc = accuracy_score(y[test_idx], probe.predict(X[test_idx]))
        
        print(f"\n📈 PROBING RESULTS:")
        print(f"  Train accuracy: {train_acc:.2f}")
        print(f"  Test accuracy: {test_acc:.2f}")
        
        # Visualize feature importance
        feature_names = ['response_length', 'positive_words', 'negative_words', 'neutral_words']
        feature_importance = np.abs(probe.coef_[0])
        
        plt.figure(figsize=(12, 5))
        
        # Feature importance plot
        plt.subplot(1, 2, 1)
        plt.bar(feature_names, feature_importance, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
        plt.title('Feature Importance for Sentiment Classification', fontsize=14, fontweight='bold')
        plt.ylabel('Absolute Coefficient Value')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # Accuracy comparison
        plt.subplot(1, 2, 2)
        accuracies = [train_acc, test_acc]
        labels = ['Train', 'Test']
        colors = ['#4ECDC4', '#FF6B6B']
        plt.bar(labels, accuracies, color=colors)
        plt.title('Model Performance', fontsize=14, fontweight='bold')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1.1)
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, v in enumerate(accuracies):
            plt.text(i, v + 0.02, f'{v:.2f}', ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        # Print insights
        print(f"\n🔍 INSIGHTS:")
        print(f"  • Model shows {'GOOD' if test_acc > 0.7 else 'MODERATE'} sentiment understanding")
        print(f"  • Test accuracy: {test_acc:.2f} (chance level: 0.50)")
        print(f"  • Most important feature: {feature_names[np.argmax(feature_importance)]}")
        print(f"  • Feature analysis reveals which response characteristics predict sentiment")
        
        # Show sample responses
        print(f"\n📝 SAMPLE RESPONSES:")
        for i, (text, response, label) in enumerate(zip(all_texts, responses, labels)):
            sentiment = "POSITIVE" if label == 1 else "NEGATIVE"
            print(f"  {sentiment}: '{text}' → '{response}'")
        
        return {
            'train_acc': train_acc,
            'test_acc': test_acc, 
            'features': feature_names, 
            'importance': feature_importance,
            'responses': responses
        }
    
    def _extract_response_features(self, response: str, original_text: str) -> List[float]:
        """Extract numerical features from model response."""
        # Simple feature extraction (simulating activation analysis)
        features = [
            len(response),  # Response length
            sum(1 for word in ['good', 'great', 'amazing', 'wonderful', 'happy', 'beautiful'] if word in response.lower()),
            sum(1 for word in ['bad', 'terrible', 'awful', 'horrible', 'sad', 'ugly'] if word in response.lower()),
            sum(1 for word in ['the', 'a', 'is', 'was', 'and', 'but'] if word in response.lower())
        ]
        return features

def main():
    """Main function to run the activation probing demo."""
    print("🧠 ACTIVATION PROBING - MECHANISTIC INTERPRETABILITY")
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
        demo = ActivationProbingDemo(API_KEY)
        results = demo.run_demo()
        
        print("\n" + "="*60)
        print("🎉 ACTIVATION PROBING DEMO COMPLETE!")
        print("="*60)
        print("\n💡 WHAT YOU LEARNED:")
        print("• How to probe for linearly encoded concepts using API responses")
        print("• How well the model distinguishes positive vs negative sentiment")
        print("• Which response features are most predictive of sentiment")
        print("• How to use logistic regression to analyze model behavior")
        
        print("\n🔬 NEXT EXPERIMENTS TO TRY:")
        print("• Change the sentiment words and see how probe accuracy changes")
        print("• Test with different types of concepts (emotions, topics, etc.)")
        print("• Analyze responses from different models (GPT-4, Claude, etc.)")
        print("• Use more sophisticated feature extraction methods")
        
    except Exception as e:
        print(f"\n❌ Error running demo: {e}")
        print("Please check your API key and internet connection.")

if __name__ == "__main__":
    main()
