"""
DEMO 4: CIRCUIT ANALYSIS using OpenAI API
Based on "Mechanistic Interpretability for AI Safety: A Review" by Bereska & Gavves

This demonstrates identifying which prompt components are important
for specific tasks by systematically modifying them.

Setup: pip install openai matplotlib numpy
"""

from openai import OpenAI
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

class CircuitAnalysisDemo:
    """
    Circuit Analysis using OpenAI API responses.
    Identifies which prompt components are critical for specific predictions.
    """
    
    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo"):
        """Initialize with OpenAI API key and model."""
        self.client = OpenAI(api_key=api_key)
        self.model = model
        print(f"🧠 CIRCUIT ANALYSIS DEMO")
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
        """Run the complete circuit analysis demonstration."""
        print("\n🎯 DEMO: Finding which prompt components are important for next-word prediction...")
        
        # Test with different sentence completion tasks
        test_cases = [
            {
                "name": "Shopping Task",
                "text": "When I go to the store, I buy",
                "components": [
                    ("When I go to the store, I buy", "full_prompt"),
                    ("I go to the store, I buy", "remove_when"),
                    ("When I go to the store, buy", "remove_i"),
                    ("When I go to the store, I", "remove_buy"),
                    ("go to the store, I buy", "remove_when_i"),
                ]
            },
            {
                "name": "Weather Task", 
                "text": "The weather today is sunny and",
                "components": [
                    ("The weather today is sunny and", "full_prompt"),
                    ("weather today is sunny and", "remove_the"),
                    ("The today is sunny and", "remove_weather"),
                    ("The weather is sunny and", "remove_today"),
                    ("The weather today sunny and", "remove_is"),
                ]
            },
            {
                "name": "Emotion Task",
                "text": "I feel happy because",
                "components": [
                    ("I feel happy because", "full_prompt"),
                    ("feel happy because", "remove_i"),
                    ("I happy because", "remove_feel"),
                    ("I feel because", "remove_happy"),
                    ("I feel happy", "remove_because"),
                ]
            }
        ]
        
        all_results = {}
        
        for test_case in test_cases:
            print(f"\n" + "="*50)
            print(f"🔍 TESTING: {test_case['name']}")
            print(f"Base text: '{test_case['text']}'")
            
            # Get baseline prediction
            baseline_response = self.get_model_response(f"Complete: {test_case['text']}", max_tokens=5)
            baseline_word = baseline_response.strip()
            print(f"Baseline prediction: '{baseline_word}'")
            
            # Test ablating different components
            component_importance = {}
            
            print(f"\nTesting component ablation:")
            
            for prompt, component_name in test_case['components']:
                response = self.get_model_response(f"Complete: {prompt}", max_tokens=5)
                response_word = response.strip()
                
                # Measure importance as change in prediction
                importance = 1.0 if response_word != baseline_word else 0.0
                component_importance[component_name] = importance
                
                status = "🔄 CHANGED" if importance == 1.0 else "➡️  UNCHANGED"
                print(f"  {component_name}: '{prompt}' → '{response_word}' {status}")
            
            # Find most important components
            sorted_components = sorted(component_importance.items(), key=lambda x: x[1], reverse=True)
            
            print(f"\n📊 Component Importance for '{test_case['name']}':")
            for component, importance in sorted_components:
                importance_text = "CRITICAL" if importance == 1.0 else "NOT CRITICAL"
                print(f"  {component}: {importance_text}")
            
            all_results[test_case['name']] = {
                'baseline': baseline_word,
                'components': component_importance,
                'sorted': sorted_components
            }
        
        # Create comprehensive visualization
        self._create_visualization(all_results)
        
        # Print insights
        print(f"\n" + "="*60)
        print("🔍 CIRCUIT ANALYSIS INSIGHTS:")
        print("="*60)
        
        for test_name, results in all_results.items():
            print(f"\n📋 {test_name.upper()}:")
            print(f"  • Baseline prediction: '{results['baseline']}'")
            
            critical_components = [comp for comp, imp in results['components'].items() if imp == 1.0]
            non_critical = [comp for comp, imp in results['components'].items() if imp == 0.0]
            
            print(f"  • Critical components: {len(critical_components)}")
            print(f"  • Non-critical components: {len(non_critical)}")
            
            if critical_components:
                print(f"  • Most critical: {critical_components[0]}")
        
        # Overall patterns
        print(f"\n🎯 OVERALL PATTERNS:")
        total_tests = len(all_results)
        total_critical = sum(len([c for c, imp in r['components'].items() if imp == 1.0]) for r in all_results.values())
        total_components = sum(len(r['components']) for r in all_results.values())
        
        print(f"  • Total tests: {total_tests}")
        print(f"  • Total critical components: {total_critical}")
        print(f"  • Total components tested: {total_components}")
        print(f"  • Average criticality: {total_critical/total_components:.1%}")
        
        return all_results
    
    def _create_visualization(self, all_results):
        """Create comprehensive visualization of circuit analysis results."""
        test_names = list(all_results.keys())
        num_tests = len(test_names)
        
        # Create subplots for each test case
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Circuit Analysis: Component Importance Across Tasks', fontsize=16, fontweight='bold')
        
        # Plot 1: Component importance heatmap
        ax1 = axes[0, 0]
        
        # Prepare data for heatmap
        all_components = set()
        for results in all_results.values():
            all_components.update(results['components'].keys())
        
        all_components = sorted(list(all_components))
        heatmap_data = np.zeros((len(all_components), num_tests))
        
        for i, test_name in enumerate(test_names):
            for j, component in enumerate(all_components):
                if component in all_results[test_name]['components']:
                    heatmap_data[j, i] = all_results[test_name]['components'][component]
        
        im = ax1.imshow(heatmap_data, cmap='RdYlGn_r', aspect='auto')
        ax1.set_xticks(range(num_tests))
        ax1.set_xticklabels([name.replace(' ', '\n') for name in test_names], rotation=45, ha='right')
        ax1.set_yticks(range(len(all_components)))
        ax1.set_yticklabels([comp.replace('_', '\n').title() for comp in all_components])
        ax1.set_title('Component Importance Heatmap\n(Red=Critical, Green=Not Critical)', fontweight='bold')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax1)
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(['Not Critical', 'Critical'])
        
        # Plot 2: Critical component count per task
        ax2 = axes[0, 1]
        critical_counts = [sum(1 for imp in results['components'].values() if imp == 1.0) 
                          for results in all_results.values()]
        
        bars = ax2.bar(range(num_tests), critical_counts, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        ax2.set_xticks(range(num_tests))
        ax2.set_xticklabels([name.replace(' ', '\n') for name in test_names], rotation=45, ha='right')
        ax2.set_ylabel('Number of Critical Components')
        ax2.set_title('Critical Components per Task', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, count in enumerate(critical_counts):
            ax2.annotate(str(count), (i, count + 0.1), ha='center', fontweight='bold')
        
        # Plot 3: Component criticality across tasks
        ax3 = axes[1, 0]
        
        # Calculate criticality percentage for each component
        component_criticality = {}
        for component in all_components:
            critical_count = sum(1 for results in all_results.values() 
                               if component in results['components'] and results['components'][component] == 1.0)
            total_count = sum(1 for results in all_results.values() if component in results['components'])
            component_criticality[component] = critical_count / total_count if total_count > 0 else 0
        
        components = list(component_criticality.keys())
        criticality_values = list(component_criticality.values())
        
        colors = ['#FF6B6B' if v > 0.5 else '#4ECDC4' for v in criticality_values]
        bars = ax3.bar(range(len(components)), criticality_values, color=colors, alpha=0.8)
        ax3.set_xticks(range(len(components)))
        ax3.set_xticklabels([comp.replace('_', '\n').title() for comp in components], rotation=45, ha='right')
        ax3.set_ylabel('Criticality Rate')
        ax3.set_title('Component Criticality Across All Tasks', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 1.1)
        
        # Add value labels on bars
        for i, value in enumerate(criticality_values):
            ax3.annotate(f'{value:.1%}', (i, value + 0.02), ha='center', fontweight='bold')
        
        # Plot 4: Summary statistics
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        # Calculate summary statistics
        total_components = sum(len(results['components']) for results in all_results.values())
        total_critical = sum(sum(1 for imp in results['components'].values() if imp == 1.0) 
                           for results in all_results.values())
        overall_criticality = total_critical / total_components
        
        # Create summary text
        summary_text = f"""
CIRCUIT ANALYSIS SUMMARY

Total Tests: {len(all_results)}
Total Components: {total_components}
Critical Components: {total_critical}
Overall Criticality: {overall_criticality:.1%}

Most Critical Components:
{chr(10).join([f"• {comp.replace('_', ' ').title()}: {component_criticality[comp]:.1%}" 
               for comp in sorted(component_criticality.items(), key=lambda x: x[1], reverse=True)[:3]])}

Least Critical Components:
{chr(10).join([f"• {comp.replace('_', ' ').title()}: {component_criticality[comp]:.1%}" 
               for comp in sorted(component_criticality.items(), key=lambda x: x[1])[:3]])}
        """
        
        ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, fontsize=12,
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8))
        
        plt.tight_layout()
        plt.show()

def main():
    """Main function to run the circuit analysis demo."""
    print("🧠 CIRCUIT ANALYSIS - MECHANISTIC INTERPRETABILITY")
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
        demo = CircuitAnalysisDemo(API_KEY)
        results = demo.run_demo()
        
        print("\n" + "="*60)
        print("🎉 CIRCUIT ANALYSIS DEMO COMPLETE!")
        print("="*60)
        print("\n💡 WHAT YOU LEARNED:")
        print("• How to identify critical prompt components systematically")
        print("• Which parts of prompts matter most for specific predictions")
        print("• How to measure component importance across different tasks")
        print("• The relationship between prompt structure and model behavior")
        
        print("\n🔬 NEXT EXPERIMENTS TO TRY:")
        print("• Test with different types of completion tasks")
        print("• Analyze component importance across different models")
        print("• Use more sophisticated ablation strategies")
        print("• Test with longer, more complex prompts")
        
    except Exception as e:
        print(f"\n❌ Error running demo: {e}")
        print("Please check your API key and internet connection.")

if __name__ == "__main__":
    main()
