"""
Shared pytest fixtures for OpenNRE testing.

This module contains common fixtures that can be used across all test files.
"""
import os
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, List
from unittest.mock import Mock, MagicMock

import pytest

# Optional imports for ML dependencies
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@pytest.fixture
def temp_dir():
    """Create a temporary directory that is cleaned up after the test."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture  
def temp_file(temp_dir):
    """Create a temporary file that is cleaned up after the test."""
    temp_file_path = temp_dir / "test_file.txt"
    temp_file_path.touch()
    yield temp_file_path


@pytest.fixture
def sample_config():
    """Provide a sample configuration dictionary for testing."""
    return {
        "model": "softmax_nn",
        "encoder": "bert",
        "max_length": 128,
        "batch_size": 32,
        "learning_rate": 1e-5,
        "num_epochs": 10,
        "hidden_size": 768,
        "num_classes": 42,
        "dropout": 0.1
    }


@pytest.fixture
def sample_relations():
    """Provide sample relation labels for testing."""
    return [
        "no_relation",
        "org:founded_by", 
        "per:employee_of",
        "per:origin",
        "org:alternate_names",
        "per:children"
    ]


@pytest.fixture
def sample_sentence_data():
    """Provide sample sentence data for relation extraction."""
    return {
        "tokens": ["John", "works", "at", "Google", "Inc", "."],
        "h": {"name": "John", "pos": [0, 1]},  # head entity
        "t": {"name": "Google Inc", "pos": [3, 5]},  # tail entity  
        "relation": "per:employee_of"
    }


@pytest.fixture
def sample_batch_data():
    """Provide sample batch data for testing."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not available")
    return {
        "word": torch.randint(0, 1000, (4, 128)),  # batch_size=4, max_length=128
        "pos1": torch.randint(0, 256, (4, 128)),
        "pos2": torch.randint(0, 256, (4, 128)), 
        "mask": torch.ones(4, 128),
        "label": torch.randint(0, 42, (4,))  # 42 classes
    }


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer for testing."""
    tokenizer = Mock()
    tokenizer.tokenize = Mock(return_value=["[CLS]", "test", "tokens", "[SEP]"])
    tokenizer.convert_tokens_to_ids = Mock(return_value=[101, 1234, 5678, 102])
    tokenizer.vocab = {"[CLS]": 101, "[SEP]": 102, "[PAD]": 0}
    return tokenizer


@pytest.fixture
def mock_encoder():
    """Mock encoder for testing."""
    encoder = Mock()
    encoder.hidden_size = 768
    if HAS_TORCH:
        encoder.forward = Mock(return_value=torch.randn(4, 768))  # batch_size=4
    else:
        encoder.forward = Mock(return_value=[[0.1] * 768] * 4)  # Mock tensor-like structure
    return encoder


@pytest.fixture
def mock_model():
    """Mock model for testing."""
    model = Mock()
    if HAS_TORCH:
        model.forward = Mock(return_value=torch.randn(4, 42))  # 42 classes
        model.parameters = Mock(return_value=[torch.randn(100, 50)])
    else:
        model.forward = Mock(return_value=[[0.1] * 42] * 4)  # Mock output
        model.parameters = Mock(return_value=[[0.1] * 50] * 100)
    model.eval = Mock()
    model.train = Mock()
    return model


@pytest.fixture
def mock_data_loader():
    """Mock data loader for testing."""
    data_loader = Mock()
    if HAS_TORCH:
        data_loader.__iter__ = Mock(return_value=iter([
            {
                "word": torch.randint(0, 1000, (2, 128)),
                "pos1": torch.randint(0, 256, (2, 128)),
                "pos2": torch.randint(0, 256, (2, 128)),
                "mask": torch.ones(2, 128),
                "label": torch.randint(0, 42, (2,))
            }
        ]))
    else:
        data_loader.__iter__ = Mock(return_value=iter([
            {
                "word": [[1, 2, 3] * 128] * 2,
                "pos1": [[1, 2, 3] * 128] * 2,
                "pos2": [[1, 2, 3] * 128] * 2,
                "mask": [[1] * 128] * 2,
                "label": [1, 2]
            }
        ]))
    data_loader.__len__ = Mock(return_value=5)
    return data_loader


@pytest.fixture
def sample_word_embeddings():
    """Provide sample word embeddings matrix."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not available")
    vocab_size = 1000
    embedding_dim = 300
    return torch.randn(vocab_size, embedding_dim)


@pytest.fixture 
def sample_relation_data():
    """Provide sample relation extraction dataset."""
    return [
        {
            "token": ["Barack", "Obama", "was", "born", "in", "Hawaii"],
            "h": {"name": "Barack Obama", "pos": [0, 2]},
            "t": {"name": "Hawaii", "pos": [5, 6]}, 
            "relation": "per:origin"
        },
        {
            "token": ["Microsoft", "was", "founded", "by", "Bill", "Gates"],
            "h": {"name": "Microsoft", "pos": [0, 1]},
            "t": {"name": "Bill Gates", "pos": [4, 6]},
            "relation": "org:founded_by"
        }
    ]


@pytest.fixture
def numpy_random_seed():
    """Set random seed for numpy for reproducible tests."""
    if not HAS_NUMPY:
        pytest.skip("NumPy not available")
    np.random.seed(42)
    yield
    # Reset to random state after test
    np.random.seed(None)


@pytest.fixture 
def torch_random_seed():
    """Set random seed for PyTorch for reproducible tests."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not available")
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
    yield
    # Reset to random state after test  
    torch.manual_seed(torch.initial_seed())


@pytest.fixture
def mock_aws_credentials(monkeypatch):
    """Mock AWS credentials for testing boto3 functionality."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test_access_key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test_secret_key") 
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")


@pytest.fixture
def sample_training_args():
    """Provide sample training arguments."""
    return {
        "model_name": "test_model",
        "save_ckpt": "test_checkpoint.pth.tar",
        "train_file": "train.json",
        "val_file": "val.json", 
        "test_file": "test.json",
        "metric": "micro_f1",
        "batch_size": 16,
        "max_epoch": 5,
        "lr": 2e-5,
        "weight_decay": 1e-5,
        "warmup_step": 300
    }


@pytest.fixture(autouse=True)
def setup_test_environment(tmp_path, monkeypatch):
    """Automatically setup test environment for each test."""
    # Change to temporary directory
    monkeypatch.chdir(tmp_path)
    
    # Set test environment variables
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # Disable CUDA for testing
    
    yield tmp_path