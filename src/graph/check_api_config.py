#!/usr/bin/env python3
"""
API Configuration Validator
===========================

Validates DashScope API configuration and connectivity
for the Neo4j RAG system.

Author: Neo4j RAG System Team
Version: 1.0
"""

import os
import sys
import time
from typing import Dict, List, Tuple, Optional


class APIConfigValidator:
    """API configuration and connectivity validator"""
    
    def __init__(self):
        """Initialize API validator"""
        self.api_key = None
        self.test_results = {}
        
    def check_api_key(self) -> Tuple[bool, str]:
        """Check if DashScope API key is configured"""
        print("🔑 Checking API key configuration...")
        print("-" * 50)
        
        # Check environment variable
        env_key = os.getenv('DASHSCOPE_API_KEY')
        if env_key:
            self.api_key = env_key
            print(f"✅ API key found in environment variable")
            print(f"   Key prefix: {env_key[:8]}...")
            return True, "Environment variable configured"
        
        # Check if key might be in test_graph.py or other config files
        config_files = ['test_graph.py', 'config.py', '.env']
        for config_file in config_files:
            if os.path.exists(config_file):
                try:
                    with open(config_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                        if 'DASHSCOPE_API_KEY' in content or 'api_key' in content.lower():
                            print(f"⚠️  API key configuration found in {config_file}")
                            print(f"   Please ensure it's properly configured")
                            return True, f"Configuration found in {config_file}"
                except Exception:
                    continue
        
        print("❌ No API key configuration found")
        print("   Please set DASHSCOPE_API_KEY environment variable")
        return False, "API key not configured"
    
    def test_dashscope_import(self) -> Tuple[bool, str]:
        """Test DashScope package import"""
        print("\n📦 Testing DashScope package import...")
        print("-" * 50)
        
        try:
            import dashscope
            print(f"✅ DashScope package imported successfully")
            
            # Try to get version
            try:
                version = getattr(dashscope, '__version__', 'unknown')
                print(f"   Version: {version}")
            except:
                print(f"   Version: unknown")
            
            return True, "Import successful"
            
        except ImportError as e:
            print(f"❌ Failed to import DashScope: {e}")
            return False, f"Import error: {e}"
        except Exception as e:
            print(f"❌ Unexpected error importing DashScope: {e}")
            return False, f"Unexpected error: {e}"
    
    def test_api_connection(self) -> Tuple[bool, str]:
        """Test API connection with a simple request"""
        print("\n🌐 Testing API connection...")
        print("-" * 50)
        
        if not self.api_key:
            print("❌ Cannot test API connection - no API key available")
            return False, "No API key available"
        
        try:
            import dashscope
            from dashscope import TextEmbedding
            
            # Set API key
            dashscope.api_key = self.api_key
            
            print("🔄 Attempting API connection test...")
            
            # Test with a simple text
            test_text = "Hello, this is a test for API connectivity"
            
            result = TextEmbedding.call(
                model="text-embedding-v2",
                input=test_text
            )
            
            if result.status_code == 200:
                print("✅ API connection successful")
                print(f"   Model: text-embedding-v2")
                print(f"   Response status: {result.status_code}")
                
                # Check embedding dimensions
                if hasattr(result, 'output') and result.output:
                    embeddings = result.output.get('embeddings', [])
                    if embeddings:
                        embedding_dim = len(embeddings[0].get('embedding', []))
                        print(f"   Embedding dimensions: {embedding_dim}")
                
                return True, "Connection successful"
            else:
                print(f"❌ API request failed with status: {result.status_code}")
                return False, f"API error: status {result.status_code}"
                
        except Exception as e:
            print(f"❌ API connection test failed: {e}")
            return False, f"Connection error: {e}"
    
    def test_embedding_generation(self) -> Tuple[bool, str]:
        """Test embedding generation with sample texts"""
        print("\n🧮 Testing embedding generation...")
        print("-" * 50)
        
        if not self.api_key:
            print("❌ Cannot test embedding generation - no API key available")
            return False, "No API key available"
        
        try:
            import dashscope
            from dashscope import TextEmbedding
            
            dashscope.api_key = self.api_key
            
            # Test texts related to academic papers
            test_texts = [
                "Machine learning algorithms for natural language processing",
                "Deep neural networks and computer vision applications",
                "Research methodology in artificial intelligence"
            ]
            
            print(f"🔄 Testing with {len(test_texts)} sample texts...")
            
            embeddings_results = []
            
            for i, text in enumerate(test_texts, 1):
                try:
                    result = TextEmbedding.call(
                        model="text-embedding-v2",
                        input=text
                    )
                    
                    if result.status_code == 200:
                        print(f"✅ Text {i}: Embedding generated successfully")
                        embeddings_results.append(True)
                    else:
                        print(f"❌ Text {i}: Failed with status {result.status_code}")
                        embeddings_results.append(False)
                        
                    # Small delay to avoid rate limiting
                    time.sleep(0.1)
                    
                except Exception as e:
                    print(f"❌ Text {i}: Error - {e}")
                    embeddings_results.append(False)
            
            success_rate = sum(embeddings_results) / len(embeddings_results)
            
            if success_rate >= 0.8:  # 80% success rate
                print(f"✅ Embedding generation test passed ({success_rate:.1%} success rate)")
                return True, f"Success rate: {success_rate:.1%}"
            else:
                print(f"⚠️  Embedding generation partially successful ({success_rate:.1%} success rate)")
                return False, f"Low success rate: {success_rate:.1%}"
                
        except Exception as e:
            print(f"❌ Embedding generation test failed: {e}")
            return False, f"Test error: {e}"
    
    def check_rate_limits(self) -> Tuple[bool, str]:
        """Check API rate limits and quotas"""
        print("\n⏱️  Checking API rate limits...")
        print("-" * 50)
        
        if not self.api_key:
            print("❌ Cannot check rate limits - no API key available")
            return False, "No API key available"
        
        try:
            import dashscope
            from dashscope import TextEmbedding
            
            dashscope.api_key = self.api_key
            
            print("🔄 Testing rapid API calls to check limits...")
            
            # Make several rapid calls to test rate limiting
            rapid_calls = 5
            successful_calls = 0
            
            for i in range(rapid_calls):
                try:
                    result = TextEmbedding.call(
                        model="text-embedding-v2",
                        input=f"Rate limit test {i+1}"
                    )
                    
                    if result.status_code == 200:
                        successful_calls += 1
                    
                    # Very short delay
                    time.sleep(0.05)
                    
                except Exception:
                    pass
            
            if successful_calls >= rapid_calls * 0.8:
                print(f"✅ Rate limit check passed ({successful_calls}/{rapid_calls} calls successful)")
                return True, f"Rate limits OK: {successful_calls}/{rapid_calls}"
            else:
                print(f"⚠️  Potential rate limiting detected ({successful_calls}/{rapid_calls} calls successful)")
                return True, f"Rate limiting detected: {successful_calls}/{rapid_calls}"
                
        except Exception as e:
            print(f"❌ Rate limit check failed: {e}")
            return False, f"Check error: {e}"
    
    def suggest_api_setup(self):
        """Suggest API setup if not configured"""
        print("\n💡 API Configuration Setup Guide:")
        print("-" * 50)
        print("1. Get DashScope API key from: https://dashscope.console.aliyun.com/")
        print("2. Set environment variable:")
        print("   Windows: set DASHSCOPE_API_KEY=your_api_key_here")
        print("   Linux/Mac: export DASHSCOPE_API_KEY=your_api_key_here")
        print("3. Or configure in your script:")
        print("   import dashscope")
        print("   dashscope.api_key = 'your_api_key_here'")
        print("\n⚠️  Important: Keep your API key secure and never commit it to version control!")
    
    def generate_report(self) -> bool:
        """Generate API configuration report"""
        print("\n📊 API Configuration Summary:")
        print("=" * 60)
        
        # Count successful tests
        passed_tests = sum(1 for result in self.test_results.values() if result[0])
        total_tests = len(self.test_results)
        
        print(f"🧪 Tests passed: {passed_tests}/{total_tests}")
        
        # Show individual test results
        for test_name, (success, message) in self.test_results.items():
            status = "✅ PASS" if success else "❌ FAIL"
            print(f"   {test_name}: {status} - {message}")
        
        # Overall status
        all_critical_passed = (
            self.test_results.get('API Key Check', (False, ''))[0] and
            self.test_results.get('Package Import', (False, ''))[0]
        )
        
        if all_critical_passed:
            print(f"\n🎯 Overall Status: ✅ API READY")
            return True
        else:
            print(f"\n🎯 Overall Status: ❌ NEEDS CONFIGURATION")
            return False
    
    def run_full_validation(self) -> bool:
        """Run complete API validation"""
        print("🎯 Neo4j RAG System - API Configuration Validator")
        print("=" * 60)
        
        # Run all tests
        tests = [
            ('API Key Check', self.check_api_key),
            ('Package Import', self.test_dashscope_import),
            ('API Connection', self.test_api_connection),
            ('Embedding Generation', self.test_embedding_generation),
            ('Rate Limits', self.check_rate_limits)
        ]
        
        for test_name, test_func in tests:
            try:
                success, message = test_func()
                self.test_results[test_name] = (success, message)
            except Exception as e:
                self.test_results[test_name] = (False, f"Test error: {e}")
        
        # Generate report
        success = self.generate_report()
        
        # Show setup guide if needed
        if not success:
            self.suggest_api_setup()
        
        return success


def main():
    """Main function"""
    validator = APIConfigValidator()
    success = validator.run_full_validation()
    
    if success:
        print("\n🎉 API configuration validation completed successfully!")
        print("💡 DashScope API is ready for use")
    else:
        print("\n❌ API configuration validation failed!")
        print("💡 Please configure DashScope API before proceeding")
    
    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
