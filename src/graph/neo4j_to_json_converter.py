#!/usr/bin/env python3
"""
Neo4j to JSON Knowledge Graph Converter
=====================================

Converts Neo4j graph data to JSON format compatible with LightRAG system.
Extracts Paper, ResearchQuestion, and Solution nodes and their relationships.

Author: Neo4j RAG System Team
Version: 1.0
"""

import json
import re
import os
from datetime import datetime
from typing import Dict, List, Any, Optional
from neo4j import GraphDatabase


class Neo4jToJsonConverter:
    """Converter class for Neo4j to JSON knowledge graph transformation"""
    
    def __init__(self, uri: str = "bolt://localhost:17687", 
                 username: str = "neo4j", 
                 password: str = "<YOUR_NEO4J_PASSWORD>"):
        """Initialize Neo4j connection"""
        self.uri = uri
        self.username = username
        self.password = password
        self.driver = None
        
    def connect(self) -> bool:
        """Establish connection to Neo4j database"""
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
            # Test connection
            with self.driver.session() as session:
                session.run("RETURN 1")
            print(f"✅ Connected to Neo4j at {self.uri}")
            return True
        except Exception as e:
            print(f"❌ Failed to connect to Neo4j: {e}")
            return False
    
    def close(self):
        """Close Neo4j connection"""
        if self.driver:
            self.driver.close()
            print("🔌 Neo4j connection closed")
    
    def create_entity_name(self, title: str) -> str:
        """Create clean entity name from paper title"""
        if not title:
            return "unknown_paper"
        
        # Remove special characters, keep letters, numbers, Chinese characters and basic symbols
        cleaned = re.sub(r'[^\w\u4e00-\u9fff\s\-_]', '', str(title))
        # Replace spaces with underscores but maintain readability
        cleaned = re.sub(r'\s+', '_', cleaned)
        # Remove leading/trailing underscores
        cleaned = cleaned.strip('_')
        
        # Limit length to avoid extremely long names
        if len(cleaned) > 100:
            cleaned = cleaned[:100]
        
        return cleaned if cleaned else "unknown_paper"
    
    def safe_get(self, record: Dict, key: str, default: Any = "") -> Any:
        """Safely get value from Neo4j record"""
        try:
            value = record.get(key, default)
            if value is None:
                return default
            return str(value).strip() if isinstance(value, str) else value
        except:
            return default
    
    def extract_papers(self) -> List[Dict]:
        """Extract all Paper nodes from Neo4j"""
        papers = []
        
        query = """
        MATCH (p:Paper)
        RETURN p.doi_norm as doi_norm, p.doi as doi, p.title as title, 
               p.authors as authors, p.year as year, p.conference as conference,
               p.venue as venue, p.citationcount as citationcount, p.abstract as abstract,
               p.core_problem as core_problem, p.related_work as related_work,
               p.preliminary_innovation_analysis as preliminary_innovation_analysis,
               p.framework_summary as framework_summary,
               p.research_question_1 as research_question_1,
               p.simplified_research_question_1 as simplified_research_question_1,
               p.solution_1 as solution_1, p.simplified_solution_1 as simplified_solution_1,
               p.research_question_2 as research_question_2,
               p.simplified_research_question_2 as simplified_research_question_2,
               p.solution_2 as solution_2, p.simplified_solution_2 as simplified_solution_2,
               p.research_question_3 as research_question_3,
               p.simplified_research_question_3 as simplified_research_question_3,
               p.solution_3 as solution_3, p.simplified_solution_3 as simplified_solution_3,
               p.research_question_4 as research_question_4,
               p.simplified_research_question_4 as simplified_research_question_4,
               p.solution_4 as solution_4, p.simplified_solution_4 as simplified_solution_4
        """
        
        try:
            with self.driver.session() as session:
                result = session.run(query)
                for record in result:
                    paper_data = dict(record)
                    papers.append(paper_data)
            
            print(f"📄 Extracted {len(papers)} Paper nodes")
            return papers
            
        except Exception as e:
            print(f"❌ Failed to extract papers: {e}")
            return []
    
    def extract_research_questions(self) -> List[Dict]:
        """Extract all ResearchQuestion nodes from Neo4j"""
        research_questions = []
        
        query = """
        MATCH (rq:ResearchQuestion)
        RETURN rq.rq_id as rq_id, rq.text as text, rq.simplified as simplified, 
               rq.doi_norm as doi_norm
        """
        
        try:
            with self.driver.session() as session:
                result = session.run(query)
                for record in result:
                    rq_data = dict(record)
                    research_questions.append(rq_data)
            
            print(f"❓ Extracted {len(research_questions)} ResearchQuestion nodes")
            return research_questions
            
        except Exception as e:
            print(f"❌ Failed to extract research questions: {e}")
            return []
    
    def extract_solutions(self) -> List[Dict]:
        """Extract all Solution nodes from Neo4j"""
        solutions = []
        
        query = """
        MATCH (s:Solution)
        RETURN s.sol_id as sol_id, s.text as text, s.simplified as simplified,
               s.doi_norm as doi_norm
        """
        
        try:
            with self.driver.session() as session:
                result = session.run(query)
                for record in result:
                    sol_data = dict(record)
                    solutions.append(sol_data)
            
            print(f"💡 Extracted {len(solutions)} Solution nodes")
            return solutions
            
        except Exception as e:
            print(f"❌ Failed to extract solutions: {e}")
            return []
    
    def extract_relationships(self) -> List[Dict]:
        """Extract all relationships from Neo4j"""
        relationships = []
        
        # Extract Paper -> ResearchQuestion relationships
        query1 = """
        MATCH (p:Paper)-[r:HAS_RESEARCH_QUESTION]->(rq:ResearchQuestion)
        RETURN p.doi_norm as src_doi_norm, rq.rq_id as tgt_rq_id, 
               type(r) as rel_type, p.title as src_title
        """
        
        # Extract ResearchQuestion -> Solution relationships  
        query2 = """
        MATCH (rq:ResearchQuestion)-[r:HAS_SOLUTION]->(s:Solution)
        RETURN rq.rq_id as src_rq_id, s.sol_id as tgt_sol_id,
               type(r) as rel_type
        """
        
        try:
            with self.driver.session() as session:
                # Get Paper -> ResearchQuestion relationships
                result1 = session.run(query1)
                for record in result1:
                    rel_data = dict(record)
                    rel_data['relationship_category'] = 'paper_to_rq'
                    relationships.append(rel_data)
                
                # Get ResearchQuestion -> Solution relationships
                result2 = session.run(query2)
                for record in result2:
                    rel_data = dict(record)
                    rel_data['relationship_category'] = 'rq_to_solution'
                    relationships.append(rel_data)
            
            print(f"🔗 Extracted {len(relationships)} relationships")
            return relationships
            
        except Exception as e:
            print(f"❌ Failed to extract relationships: {e}")
            return []
    
    def convert_to_json_format(self, papers: List[Dict], 
                              research_questions: List[Dict],
                              solutions: List[Dict],
                              relationships: List[Dict]) -> Dict[str, Any]:
        """Convert Neo4j data to JSON knowledge graph format"""
        
        print("🔄 Converting data to JSON format...")
        
        # Create mappings for entity name conversion
        doi_to_title = {p['doi_norm']: self.safe_get(p, 'title') for p in papers}
        doi_to_entity_name = {p['doi_norm']: self.create_entity_name(self.safe_get(p, 'title')) for p in papers}
        
        knowledge_graph = {
            "entities": [],
            "relationships": [],
            "chunks": [],
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "total_papers": len(papers),
                "node_types": ["paper", "research_question", "solution"],
                "description": "Academic paper research questions and solutions knowledge graph",
                "source": "Neo4j database conversion"
            }
        }
        
        # Convert Paper entities
        for paper in papers:
            doi_norm = self.safe_get(paper, 'doi_norm')
            title = self.safe_get(paper, 'title')
            
            if not title:
                continue
                
            entity_name = self.create_entity_name(title)
            
            paper_entity = {
                "entity_name": entity_name,
                "entity_type": "paper",
                "abstract": self.safe_get(paper, 'abstract'),
                "title": title,
                "authors": self.safe_get(paper, 'authors'),
                "year": self.safe_get(paper, 'year'),
                "conference": self.safe_get(paper, 'conference'),
                "venue": self.safe_get(paper, 'venue'),
                "citationCount": self.safe_get(paper, 'citationcount'),
                "core_problem": self.safe_get(paper, 'core_problem'),
                "related_work": self.safe_get(paper, 'related_work'),
                "preliminary_innovation_analysis": self.safe_get(paper, 'preliminary_innovation_analysis'),
                "framework_summary": self.safe_get(paper, 'framework_summary'),
                "source_id": doi_norm,
                "file_path": f"papers/{doi_norm}.pdf"
            }
            
            knowledge_graph["entities"].append(paper_entity)
            
            # Create document chunk
            chunk_content = f"""Paper Title: {title}
Authors: {self.safe_get(paper, 'authors')}
Year: {self.safe_get(paper, 'year')}
Conference: {self.safe_get(paper, 'conference')}
Abstract: {self.safe_get(paper, 'abstract')[:200]}..."""
            
            knowledge_graph["chunks"].append({
                "content": chunk_content,
                "source_id": doi_norm,
                "file_path": f"papers/{doi_norm}.pdf"
            })
        
        # Convert ResearchQuestion entities
        for rq in research_questions:
            rq_id = self.safe_get(rq, 'rq_id')
            doi_norm = self.safe_get(rq, 'doi_norm')
            
            if not rq_id or doi_norm not in doi_to_entity_name:
                continue
            
            paper_entity_name = doi_to_entity_name[doi_norm]
            rq_entity_name = f"{paper_entity_name}_RQ_{rq_id.split('_rq')[-1]}"
            
            rq_entity = {
                "entity_name": rq_entity_name,
                "entity_type": "research_question",
                "research_question": self.safe_get(rq, 'text'),
                "simplified_research_question": self.safe_get(rq, 'simplified'),
                "source_id": doi_norm,
                "file_path": f"papers/{doi_norm}.pdf"
            }
            
            knowledge_graph["entities"].append(rq_entity)
        
        # Convert Solution entities
        for sol in solutions:
            sol_id = self.safe_get(sol, 'sol_id')
            doi_norm = self.safe_get(sol, 'doi_norm')
            
            if not sol_id or doi_norm not in doi_to_entity_name:
                continue
            
            paper_entity_name = doi_to_entity_name[doi_norm]
            sol_entity_name = f"{paper_entity_name}_SOL_{sol_id.split('_sol')[-1]}"
            
            sol_entity = {
                "entity_name": sol_entity_name,
                "entity_type": "solution",
                "solution": self.safe_get(sol, 'text'),
                "simplified_solution": self.safe_get(sol, 'simplified'),
                "source_id": doi_norm,
                "file_path": f"papers/{doi_norm}.pdf"
            }
            
            knowledge_graph["entities"].append(sol_entity)
        
        # Convert relationships
        for rel in relationships:
            if rel['relationship_category'] == 'paper_to_rq':
                src_doi_norm = self.safe_get(rel, 'src_doi_norm')
                tgt_rq_id = self.safe_get(rel, 'tgt_rq_id')
                
                if src_doi_norm in doi_to_entity_name and tgt_rq_id:
                    paper_entity_name = doi_to_entity_name[src_doi_norm]
                    rq_entity_name = f"{paper_entity_name}_RQ_{tgt_rq_id.split('_rq')[-1]}"
                    
                    relationship = {
                        "src_id": paper_entity_name,
                        "tgt_id": rq_entity_name,
                        "description": f"Paper proposes research question {tgt_rq_id.split('_rq')[-1]}",
                        "keywords": f"has_research_question_{tgt_rq_id.split('_rq')[-1]}",
                        "weight": 1.0,
                        "source_id": src_doi_norm,
                        "file_path": f"papers/{src_doi_norm}.pdf"
                    }
                    
                    knowledge_graph["relationships"].append(relationship)
            
            elif rel['relationship_category'] == 'rq_to_solution':
                src_rq_id = self.safe_get(rel, 'src_rq_id')
                tgt_sol_id = self.safe_get(rel, 'tgt_sol_id')
                
                if src_rq_id and tgt_sol_id:
                    # Extract doi_norm from rq_id and sol_id
                    rq_doi_norm = '_'.join(src_rq_id.split('_')[:-1])
                    sol_doi_norm = '_'.join(tgt_sol_id.split('_')[:-1])
                    
                    if rq_doi_norm == sol_doi_norm and rq_doi_norm in doi_to_entity_name:
                        paper_entity_name = doi_to_entity_name[rq_doi_norm]
                        rq_num = src_rq_id.split('_rq')[-1]
                        sol_num = tgt_sol_id.split('_sol')[-1]
                        
                        rq_entity_name = f"{paper_entity_name}_RQ_{rq_num}"
                        sol_entity_name = f"{paper_entity_name}_SOL_{sol_num}"
                        
                        relationship = {
                            "src_id": rq_entity_name,
                            "tgt_id": sol_entity_name,
                            "description": f"Solution for research question {rq_num}",
                            "keywords": f"solved_by_solution_{sol_num}",
                            "weight": 1.0,
                            "source_id": rq_doi_norm,
                            "file_path": f"papers/{rq_doi_norm}.pdf"
                        }
                        
                        knowledge_graph["relationships"].append(relationship)
        
        # Update metadata statistics
        knowledge_graph["metadata"].update({
            "total_entities": len(knowledge_graph["entities"]),
            "total_relationships": len(knowledge_graph["relationships"]),
            "total_chunks": len(knowledge_graph["chunks"]),
            "entity_types_count": {
                "paper": len([e for e in knowledge_graph["entities"] if e["entity_type"] == "paper"]),
                "research_question": len([e for e in knowledge_graph["entities"] if e["entity_type"] == "research_question"]),
                "solution": len([e for e in knowledge_graph["entities"] if e["entity_type"] == "solution"])
            }
        })
        
        print("✅ Data conversion completed")
        return knowledge_graph
    
    def save_json(self, kg_data: Dict[str, Any], output_path: str = "data/final_custom_kg_papers.json") -> bool:
        """Save knowledge graph to JSON file"""
        try:
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(kg_data, f, ensure_ascii=False, indent=2)
            
            print(f"💾 Knowledge graph saved to: {output_path}")
            return True
        except Exception as e:
            print(f"❌ Failed to save file: {e}")
            return False
    
    def print_statistics(self, kg_data: Dict[str, Any]):
        """Print knowledge graph statistics"""
        print("\n📊 Knowledge Graph Statistics:")
        print("=" * 50)
        
        metadata = kg_data.get("metadata", {})
        
        print(f"📄 Total papers: {metadata.get('total_papers', 0)}")
        print(f"🏷️ Total entities: {metadata.get('total_entities', 0)}")
        print(f"🔗 Total relationships: {metadata.get('total_relationships', 0)}")
        print(f"📝 Total document chunks: {metadata.get('total_chunks', 0)}")
        
        print(f"\n📋 Entity type distribution:")
        entity_counts = metadata.get('entity_types_count', {})
        for entity_type, count in entity_counts.items():
            print(f"   {entity_type}: {count} entities")
        
        print(f"\n🌳 Graph structure:")
        papers = entity_counts.get('paper', 0)
        rqs = entity_counts.get('research_question', 0)
        sols = entity_counts.get('solution', 0)
        
        if papers > 0:
            print(f"   Average research questions per paper: {rqs/papers:.1f}")
            print(f"   Average solutions per paper: {sols/papers:.1f}")
    
    def validate_json_format(self, kg_data: Dict[str, Any]) -> bool:
        """Validate knowledge graph JSON format"""
        print("\n🔍 Validating knowledge graph data...")
        
        try:
            # Check basic structure
            if not isinstance(kg_data, dict):
                print("❌ Knowledge graph data must be a dictionary")
                return False
            
            entities = kg_data.get("entities", [])
            relationships = kg_data.get("relationships", [])
            
            # Validate entities
            entity_names = set()
            for i, entity in enumerate(entities):
                if not isinstance(entity, dict):
                    print(f"❌ Entity {i} is not a dictionary")
                    return False
                
                if "entity_name" not in entity or "entity_type" not in entity:
                    print(f"❌ Entity {i} missing required fields (entity_name, entity_type)")
                    return False
                
                entity_names.add(entity["entity_name"])
            
            # Validate relationships
            for i, rel in enumerate(relationships):
                if not isinstance(rel, dict):
                    print(f"❌ Relationship {i} is not a dictionary")
                    return False
                
                if "src_id" not in rel or "tgt_id" not in rel:
                    print(f"❌ Relationship {i} missing required fields (src_id, tgt_id)")
                    return False
                
                # Check if relationship references existing entities
                if rel["src_id"] not in entity_names:
                    print(f"❌ Relationship {i} source entity does not exist: {rel['src_id']}")
                    return False
                
                if rel["tgt_id"] not in entity_names:
                    print(f"❌ Relationship {i} target entity does not exist: {rel['tgt_id']}")
                    return False
            
            print("✅ Knowledge graph format validation passed")
            return True
            
        except Exception as e:
            print(f"❌ Validation error: {e}")
            return False
    
    def convert_neo4j_to_json(self, output_path: str = "data/final_custom_kg_papers.json") -> bool:
        """Main conversion method"""
        print("🚀 Starting Neo4j to JSON conversion...")
        print("=" * 60)
        
        # Connect to Neo4j
        if not self.connect():
            return False
        
        try:
            # Extract data from Neo4j
            papers = self.extract_papers()
            research_questions = self.extract_research_questions()
            solutions = self.extract_solutions()
            relationships = self.extract_relationships()
            
            if not papers:
                print("❌ No papers found in database")
                return False
            
            # Convert to JSON format
            kg_data = self.convert_to_json_format(papers, research_questions, solutions, relationships)
            
            # Validate data
            if not self.validate_json_format(kg_data):
                print("❌ Data validation failed")
                return False
            
            # Print statistics
            self.print_statistics(kg_data)
            
            # Save to file
            if self.save_json(kg_data, output_path):
                print(f"\n🎉 Conversion completed successfully!")
                print(f"📁 Output file: {output_path}")
                print(f"💡 Ready to use with LightRAG system")
                return True
            else:
                print("❌ Failed to save output file")
                return False
                
        except Exception as e:
            print(f"❌ Conversion failed: {e}")
            return False
        finally:
            self.close()


def main():
    """Main function"""
    print("🎯 Neo4j to JSON Knowledge Graph Converter")
    print("=" * 60)
    
    # Initialize converter
    converter = Neo4jToJsonConverter()
    
    # Run conversion
    output_path = "data/final_custom_kg_papers.json"
    success = converter.convert_neo4j_to_json(output_path)
    
    if success:
        print("\n✅ All tasks completed successfully!")
    else:
        print("\n❌ Conversion failed!")
    
    return success


if __name__ == "__main__":
    main()