import unittest
import torch
import torch.nn as nn
from utils.optimizers import get_optimizer, Muon

class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 2D visual-like weight and 1D bias
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        # 2D fully connected layer weight and 1D bias
        self.fc = nn.Linear(8 * 4 * 4, 2)
        # 1D layernorm-like weight
        self.ln = nn.LayerNorm(2)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return self.ln(x)

class TestMuonOptimizer(unittest.TestCase):
    def test_muon_instantiation(self):
        model = ToyModel()
        params = [
            {"params": model.conv.parameters(), "lr": 1e-4, "is_backbone": True},
            {"params": model.fc.parameters(), "lr": 1e-3, "is_backbone": False}
        ]
        
        optimizer = get_optimizer(params, optim_type="Muon", wd=1e-2)
        self.assertIsInstance(optimizer, Muon)
        
        # Verify param group settings
        for group in optimizer.param_groups:
            if group.get("is_backbone", False):
                self.assertTrue(group["use_muon"])
                self.assertEqual(group["lr"], 1e-4)
            else:
                self.assertFalse(group["use_muon"])
                self.assertEqual(group["lr"], 1e-3)
                
            self.assertEqual(group["momentum"], 0.95)
            self.assertEqual(group["weight_decay"], 1e-2)

    def test_optimization_step(self):
        model = ToyModel()
        params = [
            {"params": model.parameters(), "lr": 1e-3, "is_backbone": True}
        ]
        
        optimizer = get_optimizer(params, optim_type="Muon", wd=1e-2)
        
        # Initial weights copy for change verification
        init_conv_weight = model.conv.weight.clone()
        init_conv_bias = model.conv.bias.clone()
        init_fc_weight = model.fc.weight.clone()
        init_fc_bias = model.fc.bias.clone()
        
        # Toy input and forward pass
        x = torch.randn(2, 3, 4, 4)
        y = torch.tensor([0, 1], dtype=torch.long)
        
        out = model(x)
        criterion = nn.CrossEntropyLoss()
        loss = criterion(out, y)
        
        # Backward
        loss.backward()
        
        # Optimization step
        optimizer.step()
        
        # Verify that weights are updated
        # 1. 2D/4D weights (should be updated via Muon)
        self.assertFalse(torch.allclose(model.conv.weight, init_conv_weight))
        self.assertFalse(torch.allclose(model.fc.weight, init_fc_weight))
        
        # 2. 1D parameters (biases should be updated via AdamW fallback)
        self.assertFalse(torch.allclose(model.conv.bias, init_conv_bias))
        self.assertFalse(torch.allclose(model.fc.bias, init_fc_bias))
        
        # Check that optimizer state was populated
        # Conv weight is 4D (>=2D), so it should have 'momentum_buffer' in its state
        conv_weight_state = optimizer.state[model.conv.weight]
        self.assertIn("momentum_buffer", conv_weight_state)
        self.assertNotIn("exp_avg", conv_weight_state)
        
        # Conv bias is 1D, so it should have 'exp_avg' and 'exp_avg_sq' in its state (AdamW)
        conv_bias_state = optimizer.state[model.conv.bias]
        self.assertNotIn("momentum_buffer", conv_bias_state)
        self.assertIn("exp_avg", conv_bias_state)
        self.assertIn("exp_avg_sq", conv_bias_state)

if __name__ == "__main__":
    unittest.main()
