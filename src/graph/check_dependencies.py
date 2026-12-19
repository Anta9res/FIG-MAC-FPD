#!/usr/bin/env python3
"""
Dependency Environment Checker
=============================

Validates all required Python packages and environment configuration
for the Neo4j RAG system.

Author: Neo4j RAG System Team
Version: 1.0
"""

import sys
import importlib
import subprocess
from typing import Dict, List, Tuple


class DependencyChecker:
    """Dependency validation and environment checker"""
    
    def __init__(self):
        """Initialize dependency checker"""
        self.required_packages = {
            'neo4j': '>=5.0.0',
            'numpy': '>=1.21.0', 
            'pandas': '>=1.3.0',
            'json': 'builtin',
            'os': 'builtin',
            'sys': 'builtin',
            're': 'builtin',
            'datetime': 'builtin'
        }
        
        self.optional_packages = {
            'faiss': '>=1.7.0',
            'dashscope': '>=1.0.0',
            'matplotlib': '>=3.0.0',
            'seaborn': '>=0.11.0',
            'tqdm': '>=4.0.0'
        }
        
        self.results = {
            'required': {},
            'optional': {},
            'missing_required': [],
            'missing_optional': []
        }
    
    def check_python_version(self) -> Tuple[bool, str]:
        """Check Python version compatibility"""
        version = sys.version_info
        version_str = f"{version.major}.{version.minor}.{version.micro}"
        
        if version.major >= 3 and version.minor >= 8:
            return True, f"Python {version_str} - Compatible"
        else:
            return False, f"Python {version_str} - Requires Python 3.8+"
    
    def get_package_version(self, package_name: str) -> str:
        """Get installed package version"""
        try:
            if package_name in ['json', 'os', 'sys', 're', 'datetime']:
                return 'builtin'
            
            module = importlib.import_module(package_name)
            
            # Try different version attributes
            for attr in ['__version__', 'version', 'VERSION']:
                if hasattr(module, attr):
                    version = getattr(module, attr)
                    return str(version) if version else 'unknown'
            
            return 'unknown'
            
        except ImportError:
            return None
        except Exception:
            return 'error'
    
    def check_package(self, package_name: str) -> Tuple[bool, str, str]:
        """Check if package is available and get version"""
        try:
            importlib.import_module(package_name)
            version = self.get_package_version(package_name)
            return True, version, "Available"
        except ImportError:
            return False, None, "Not installed"
        except Exception as e:
            return False, None, f"Error: {str(e)}"
    
    def check_required_packages(self):
        """Check all required packages"""
        print("🔍 Checking required packages...")
        print("-" * 50)
        
        for package, min_version in self.required_packages.items():
            available, version, status = self.check_package(package)
            
            if available:
                print(f"✅ {package:<15} - {version:<15} ({status})")
                self.results['required'][package] = {
                    'available': True,
                    'version': version,
                    'status': status
                }
            else:
                print(f"❌ {package:<15} - {status}")
                self.results['required'][package] = {
                    'available': False,
                    'version': None,
                    'status': status
                }
                self.results['missing_required'].append(package)
    
    def check_optional_packages(self):
        """Check all optional packages"""
        print("\n🔍 Checking optional packages...")
        print("-" * 50)
        
        for package, min_version in self.optional_packages.items():
            available, version, status = self.check_package(package)
            
            if available:
                print(f"✅ {package:<15} - {version:<15} ({status})")
                self.results['optional'][package] = {
                    'available': True,
                    'version': version,
                    'status': status
                }
            else:
                print(f"⚠️  {package:<15} - {status}")
                self.results['optional'][package] = {
                    'available': False,
                    'version': None,
                    'status': status
                }
                self.results['missing_optional'].append(package)
    
    def check_file_access(self) -> bool:
        """Check file system access for required files"""
        print("\n📁 Checking file access...")
        print("-" * 50)
        
        required_files = [
            "data/final_custom_kg_papers.json",
            "test_graph.py"
        ]
        
        all_accessible = True
        
        for file_path in required_files:
            try:
                import os
                if os.path.exists(file_path):
                    if os.access(file_path, os.R_OK):
                        print(f"✅ {file_path:<35} - Readable")
                    else:
                        print(f"❌ {file_path:<35} - Not readable")
                        all_accessible = False
                else:
                    print(f"⚠️  {file_path:<35} - File not found")
                    if "test_graph.py" in file_path:
                        all_accessible = False  # test_graph.py is required
            except Exception as e:
                print(f"❌ {file_path:<35} - Error: {e}")
                all_accessible = False
        
        return all_accessible
    
    def suggest_installations(self):
        """Suggest installation commands for missing packages"""
        if self.results['missing_required']:
            print("\n💡 Required package installation commands:")
            print("-" * 50)
            for package in self.results['missing_required']:
                print(f"<ANACONDA_ROOT>\\python.exe -m pip install {package}")
        
        if self.results['missing_optional']:
            print("\n💡 Optional package installation commands:")
            print("-" * 50)
            for package in self.results['missing_optional']:
                if package == 'faiss':
                    print(f"<ANACONDA_ROOT>\\python.exe -m pip install faiss-cpu")
                else:
                    print(f"<ANACONDA_ROOT>\\python.exe -m pip install {package}")
    
    def generate_report(self) -> bool:
        """Generate final dependency report"""
        print("\n📊 Dependency Check Summary:")
        print("=" * 60)
        
        # Python version check
        py_ok, py_msg = self.check_python_version()
        print(f"🐍 {py_msg}")
        
        # Required packages summary
        required_ok = len(self.results['missing_required']) == 0
        total_required = len(self.required_packages)
        available_required = total_required - len(self.results['missing_required'])
        
        print(f"📦 Required packages: {available_required}/{total_required} available")
        
        # Optional packages summary  
        total_optional = len(self.optional_packages)
        available_optional = total_optional - len(self.results['missing_optional'])
        
        print(f"🎁 Optional packages: {available_optional}/{total_optional} available")
        
        # File access check
        files_ok = self.check_file_access()
        
        # Overall status
        overall_ok = py_ok and required_ok and files_ok
        
        print(f"\n🎯 Overall Status: {'✅ READY' if overall_ok else '❌ NEEDS ATTENTION'}")
        
        if not overall_ok:
            print("\n⚠️  Issues found:")
            if not py_ok:
                print("   - Python version incompatible")
            if not required_ok:
                print(f"   - {len(self.results['missing_required'])} required packages missing")
            if not files_ok:
                print("   - File access issues detected")
        
        return overall_ok
    
    def run_full_check(self) -> bool:
        """Run complete dependency check"""
        print("🎯 Neo4j RAG System - Dependency Environment Checker")
        print("=" * 60)
        
        # Check packages
        self.check_required_packages()
        self.check_optional_packages()
        
        # Generate suggestions
        self.suggest_installations()
        
        # Generate final report
        return self.generate_report()


def main():
    """Main function"""
    checker = DependencyChecker()
    success = checker.run_full_check()
    
    if success:
        print("\n🎉 Environment check completed successfully!")
        print("💡 System is ready for Neo4j RAG execution")
    else:
        print("\n❌ Environment check failed!")
        print("💡 Please resolve the issues above before proceeding")
    
    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
