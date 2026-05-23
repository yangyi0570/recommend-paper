"""Paper metadata storage.

Handles persistence of paper metadata to local JSON files.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class PaperMetadataStore:
    """Store and retrieve paper metadata from local JSON files."""

    def __init__(self, storage_path: str = "./data/papers/metadata"):
        """Initialize the metadata store.
        
        Args:
            storage_path: Base directory for storing metadata files
        """
        self.storage_path = Path(storage_path)
        self._ensure_storage_exists()

    def _ensure_storage_exists(self):
        """Create storage directory if it doesn't exist."""
        self.storage_path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Metadata storage ready at: {self.storage_path}")

    def save_paper(self, paper_data: dict) -> dict:
        """Save a single paper's metadata.
        
        Args:
            paper_data: Paper metadata dict (must have 'arxiv_id')
            
        Returns:
            The saved paper data with additional metadata
        """
        arxiv_id = paper_data.get("arxiv_id")
        if not arxiv_id:
            raise ValueError("Paper data must contain 'arxiv_id'")

        # Sanitize arxiv_id for filename (remove version etc.)
        safe_id = arxiv_id.replace("/", "_")
        filename = f"{safe_id}.json"
        filepath = self.storage_path / filename

        # Add storage metadata
        paper_data["stored_at"] = datetime.now().isoformat()
        paper_data["metadata_file"] = str(filepath)

        # Write to file
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(paper_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved paper metadata: {arxiv_id} -> {filepath}")
        return paper_data

    def save_batch(self, papers: List[dict]) -> List[dict]:
        """Save multiple papers' metadata.
        
        Args:
            papers: List of paper metadata dicts
            
        Returns:
            List of saved paper data
        """
        saved = []
        for paper in papers:
            try:
                saved_paper = self.save_paper(paper)
                saved.append(saved_paper)
            except Exception as e:
                logger.error(f"Failed to save paper {paper.get('arxiv_id', 'unknown')}: {e}")
                continue

        logger.info(f"Batch save completed: {len(saved)}/{len(papers)} papers saved")
        return saved

    def load_paper(self, arxiv_id: str) -> Optional[dict]:
        """Load a paper's metadata by arXiv ID.
        
        Args:
            arxiv_id: arXiv ID of the paper
            
        Returns:
            Paper metadata dict or None if not found
        """
        safe_id = arxiv_id.replace("/", "_")
        filename = f"{safe_id}.json"
        filepath = self.storage_path / filename

        if not filepath.exists():
            logger.warning(f"Paper metadata not found: {arxiv_id}")
            return None

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load paper {arxiv_id}: {e}")
            return None

    def list_papers(self) -> List[dict]:
        """List all papers in the metadata store.
        
        Returns:
            List of basic paper info (arxiv_id, title, stored_at)
        """
        papers = []
        
        for filepath in self.storage_path.glob("*.json"):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    papers.append({
                        "arxiv_id": data.get("arxiv_id"),
                        "title": data.get("title"),
                        "stored_at": data.get("stored_at"),
                        "file": str(filepath),
                    })
            except Exception as e:
                logger.error(f"Failed to read {filepath}: {e}")
                continue

        # Sort by stored_at descending
        papers.sort(key=lambda x: x.get("stored_at", ""), reverse=True)
        return papers

    def exists(self, arxiv_id: str) -> bool:
        """Check if a paper's metadata already exists.
        
        Args:
            arxiv_id: arXiv ID to check
            
        Returns:
            True if metadata file exists
        """
        safe_id = arxiv_id.replace("/", "_")
        filename = f"{safe_id}.json"
        filepath = self.storage_path / filename
        return filepath.exists()

    def delete_paper(self, arxiv_id: str) -> bool:
        """Delete a paper's metadata.
        
        Args:
            arxiv_id: arXiv ID to delete
            
        Returns:
            True if deleted successfully
        """
        safe_id = arxiv_id.replace("/", "_")
        filename = f"{safe_id}.json"
        filepath = self.storage_path / filename

        if filepath.exists():
            try:
                filepath.unlink()
                logger.info(f"Deleted paper metadata: {arxiv_id}")
                return True
            except Exception as e:
                logger.error(f"Failed to delete paper {arxiv_id}: {e}")
                return False
        
        return False

    def get_stats(self) -> dict:
        """Get storage statistics.
        
        Returns:
            Dict with storage statistics
        """
        files = list(self.storage_path.glob("*.json"))
        return {
            "total_papers": len(files),
            "storage_path": str(self.storage_path),
            "storage_size_mb": sum(f.stat().st_size for f in files) / (1024 * 1024),
        }
