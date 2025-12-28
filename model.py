import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepFM(nn.Module):
    def __init__(self, feat_sizes, embedding_size=16, hidden_dims=[256, 128, 64], dropout=0.5, num_classes=1):
        super(DeepFM, self).__init__()
        self.feat_sizes = feat_sizes
        self.field_size = len(feat_sizes)
        self.embedding_size = embedding_size
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        
        # FM Component
        # 1st order (Linear)
        self.fm_first_order_embeddings = nn.ModuleList([
            nn.Embedding(feature_size, 1) for feature_size in feat_sizes
        ])
        
        # 2nd order (Interactions)
        self.fm_second_order_embeddings = nn.ModuleList([
            nn.Embedding(feature_size, embedding_size) for feature_size in feat_sizes
        ])
        
        # Deep Component
        self.deep_embeddings = self.fm_second_order_embeddings # Share embeddings
        
        input_dim = self.field_size * embedding_size
        
        layers = []
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            # Xavier Initialization
            nn.init.xavier_uniform_(layers[-1].weight)
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
            
        layers.append(nn.Linear(input_dim, num_classes))
        self.deep = nn.Sequential(*layers)
        
    def forward(self, x):
        # x shape: (batch_size, field_size)
        
        # FM First Order
        fm_first_order_emb_arr = []
        for i, emb in enumerate(self.fm_first_order_embeddings):
            # x[:, i] is (batch_size, ) -> unsqueeze -> (batch_size, 1)
            fm_first_order_emb_arr.append(emb(x[:, i].unsqueeze(1)))
            
        # (batch_size, field_size, 1)
        fm_first_order = torch.cat(fm_first_order_emb_arr, dim=1)
        
        # Sum over field_size -> (batch_size, 1)
        fm_first_order_sum = torch.sum(fm_first_order, dim=1)
        
        # FM Second Order
        fm_second_order_emb_arr = []
        for i, emb in enumerate(self.fm_second_order_embeddings):
            fm_second_order_emb_arr.append(emb(x[:, i].unsqueeze(1)))
            
        # (batch_size, field_size, embedding_size)
        fm_embeddings = torch.cat(fm_second_order_emb_arr, dim=1)
        
        # Sum of square of embeddings
        sum_square = torch.pow(torch.sum(fm_embeddings, dim=1), 2)
        # Square of sum of embeddings
        square_sum = torch.sum(torch.pow(fm_embeddings, 2), dim=1)
        
        # 0.5 * (sum_square - square_sum) -> (batch_size, embedding_size)
        fm_second_order = 0.5 * (sum_square - square_sum)
        
        # Sum over embedding_size -> (batch_size, 1)
        fm_second_order = torch.sum(fm_second_order, dim=1, keepdim=True)
        
        # Deep Component
        # Flatten embeddings: (batch_size, field_size * embedding_size)
        deep_input = fm_embeddings.view(x.size(0), -1)
        deep_out = self.deep(deep_input)
        
        # Final Sum
        total_sum = fm_first_order_sum + fm_second_order + deep_out
        
        # Remove sigmoid here to use BCEWithLogitsLoss for better stability
        return total_sum
