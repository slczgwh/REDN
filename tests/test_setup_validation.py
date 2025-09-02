"""
Validation tests to verify the testing infrastructure setup.

These tests ensure that:
- pytest is working correctly
- fixtures are accessible
- coverage reporting works
- basic imports from the opennre package work
"""
import pytest
import sys
import os
from pathlib import Path

# Add the project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_pytest_is_working():
    """Basic test to verify pytest is functioning."""
    assert True


def test_fixtures_are_accessible(sample_config, temp_dir):
    """Test that shared fixtures from conftest.py are accessible."""
    # Test sample_config fixture
    assert isinstance(sample_config, dict)
    assert "model" in sample_config
    assert "batch_size" in sample_config
    
    # Test temp_dir fixture
    assert temp_dir.exists()
    assert temp_dir.is_dir()


def test_opennre_imports():
    """Test that basic opennre package imports work."""
    try:
        import opennre
        assert hasattr(opennre, '__init__')
    except ImportError as e:
        pytest.skip(f"OpenNRE package not yet installed: {e}")


@pytest.mark.unit
def test_unit_marker():
    """Test that custom pytest markers work."""
    assert True


@pytest.mark.integration  
def test_integration_marker():
    """Test that integration marker works."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test that slow marker works.""" 
    assert True


def test_mock_fixtures(mock_tokenizer, mock_encoder, mock_model):
    """Test that mock fixtures are working."""
    # Test mock tokenizer
    tokens = mock_tokenizer.tokenize("test")
    assert tokens == ["[CLS]", "test", "tokens", "[SEP]"]
    
    # Test mock encoder has expected attributes
    assert hasattr(mock_encoder, 'hidden_size')
    assert mock_encoder.hidden_size == 768
    
    # Test mock model has expected methods
    assert hasattr(mock_model, 'forward')
    assert hasattr(mock_model, 'eval')
    assert hasattr(mock_model, 'train')


def test_sample_data_fixtures(sample_sentence_data, sample_batch_data, sample_relations):
    """Test that sample data fixtures provide expected structure."""
    # Test sentence data
    assert "tokens" in sample_sentence_data
    assert "h" in sample_sentence_data  # head entity
    assert "t" in sample_sentence_data  # tail entity
    assert "relation" in sample_sentence_data
    
    # Test batch data has torch tensors
    assert "word" in sample_batch_data
    assert "label" in sample_batch_data
    
    # Test relations list
    assert isinstance(sample_relations, list)
    assert len(sample_relations) > 0
    assert "no_relation" in sample_relations


def test_random_seeds():
    """Test that random seed fixtures work for reproducible tests."""
    try:
        import numpy as np
        # Test numpy seed if available
        np.random.seed(42)
        rand1 = np.random.rand()
        np.random.seed(42)  # Reset to same seed
        rand2 = np.random.rand()
        assert rand1 == rand2
    except ImportError:
        pass
    
    try:
        import torch
        # Test torch seed if available
        torch.manual_seed(42)
        tensor1 = torch.randn(5)
        torch.manual_seed(42)  # Reset to same seed
        tensor2 = torch.randn(5)
        assert torch.allclose(tensor1, tensor2)
    except ImportError:
        pass


def test_temp_file_fixture(temp_file):
    """Test temporary file fixture."""
    assert temp_file.exists()
    assert temp_file.is_file()
    
    # Write and read from temp file
    temp_file.write_text("test content")
    content = temp_file.read_text()
    assert content == "test content"


def test_environment_setup():
    """Test that test environment is properly configured."""
    # Check that we're in testing mode
    assert os.getenv("TESTING") == "1"
    
    # Check CUDA is disabled for testing
    assert os.getenv("CUDA_VISIBLE_DEVICES") == ""


class TestClassExample:
    """Example test class to verify class-based test discovery."""
    
    def test_class_method(self):
        """Test method within a test class."""
        assert True
        
    def test_another_class_method(self, sample_config):
        """Test class method using fixtures."""
        assert isinstance(sample_config, dict)


def test_coverage_will_include_this_function():
    """This function should be included in coverage reports."""
    result = 2 + 2
    assert result == 4
    return result