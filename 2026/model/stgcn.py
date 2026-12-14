"""
STGCN 대리모델 정의.

통제 시나리오의 교통 변화량을 예측하는 시공간 그래프 신경망이다.
링크 하나가 그래프의 노드 하나이고, 입력은 과거 INPUT_STEPS 인터벌의
교통 특성과 통제 조건, 출력은 미래 HORIZON_STEPS 인터벌의 교통 특성이다.

계산 순서
  1. 시간 합성곱(tconv1) : 링크마다 독립적으로 과거 시계열 패턴을 뽑는다.
  2. 임베딩 결합         : 선택적으로 링크 정체성 임베딩과 시간 슬롯 임베딩을 이어 붙인다.
  3. 공간 계층(gnns)     : 매 시각마다 이웃 링크와 정보를 교환한다 (GCN 또는 GAT, 기본 2층).
  4. 시간 합성곱(tconv2) : 공간 전파 결과 위에서 다시 시간 패턴을 뽑는다.
  5. 선형층(out)         : 링크별로 시간 x 채널을 미래 인터벌 x 특성으로 바꾼다.
  6. 잔차 게이트(alpha)  : 마지막 관측값에 특성별 학습 계수 alpha 를 곱해 더한다.
                           alpha 는 0 에서 시작해 필요한 만큼만 persistence 쪽으로 이동한다.

체크포인트 호환
  tconv1, node_emb, slot_emb, gnns, tconv2, out, alpha 는 state_dict 키가 되므로
  이름을 바꾸면 기존 체크포인트(stgcn_gcn_s*.pt)를 읽을 수 없다.
"""
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, GCNConv


class STGCN(nn.Module):
    """시간 합성곱 → 그래프 합성곱 → 시간 합성곱 구조의 대리모델."""

    def __init__(self, input_steps, horizon_steps, in_features, out_features,
                 hidden_channels=16, spatial_layer="gcn", temporal_channels=16,
                 gnn_layers=2, n_nodes=None, node_embedding_dim=0, zero_init_output=True,
                 residual_gate=True, n_slots=None, slot_embedding_dim=0, dropout=0.0):
        """
        input_steps        : 입력 인터벌 수
        horizon_steps      : 예측 인터벌 수
        in_features        : 입력 특성 수 (교통 특성 + 통제 조건)
        out_features       : 예측할 교통 특성 수
        hidden_channels    : 공간 계층 출력 채널 수
        spatial_layer      : "gcn" 또는 "gat"
        temporal_channels  : 시간 합성곱 출력 채널 수
        gnn_layers         : 공간 계층 수
        n_nodes            : 링크 수. 링크 임베딩을 쓸 때만 필요하다
        node_embedding_dim : 링크 임베딩 차원. 0 이면 쓰지 않는다
        zero_init_output   : 출력층 가중치를 0 으로 초기화할지
        residual_gate      : 마지막 관측값을 alpha 배 더할지
        n_slots            : 시간 슬롯 수. 슬롯 임베딩을 쓸 때만 필요하다
        slot_embedding_dim : 슬롯 임베딩 차원. 0 이면 쓰지 않는다
        dropout            : 공간 계층 사이 dropout 비율
        """
        super().__init__()
        self.input_steps = input_steps
        self.horizon_steps = horizon_steps
        self.in_features = in_features
        self.out_features = out_features
        self.spatial_layer = spatial_layer
        self.tconv1 = nn.Conv1d(in_features, temporal_channels, 3, padding=1)

        # 링크 정체성. 가중치가 전 링크 공유라 임베딩이 없으면
        # 모델이 "이 링크가 원래 얼마나 붐비는지"를 알 방법이 없다.
        self.node_emb = None
        if node_embedding_dim and n_nodes:
            self.node_emb = nn.Embedding(n_nodes, node_embedding_dim)
            nn.init.normal_(self.node_emb.weight, std=0.02)
        embedding_channels = node_embedding_dim if self.node_emb is not None else 0

        # 시간 슬롯. 링크가 아니라 샘플마다 하나이며 전 링크에 동일하게 붙는다.
        self.slot_emb = None
        if slot_embedding_dim and n_slots:
            self.slot_emb = nn.Embedding(n_slots, slot_embedding_dim)
            nn.init.normal_(self.slot_emb.weight, std=0.02)
            embedding_channels += slot_embedding_dim

        def make_spatial_layer(in_channels, out_channels):
            if spatial_layer == "gcn":
                return GCNConv(in_channels, out_channels)
            return GATConv(in_channels, out_channels, heads=1)

        channels = [temporal_channels + embedding_channels] + [hidden_channels] * gnn_layers
        self.gnns = nn.ModuleList([make_spatial_layer(channels[layer], channels[layer + 1])
                                   for layer in range(gnn_layers)])
        self.tconv2 = nn.Conv1d(hidden_channels, temporal_channels, 3, padding=1)
        self.out = nn.Linear(input_steps * temporal_channels, horizon_steps * out_features)
        self.activation = nn.ReLU()
        self.dropout_layer = nn.Dropout(dropout) if dropout else None

        # 출력층을 0 으로 두면 학습 시작 시점 예측이 곧 링크 평균(hist_avg 수준)이다.
        if zero_init_output:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        # 출력 = alpha * 마지막 관측 + 모델 출력. alpha 는 특성별로 학습된다.
        self.alpha = nn.Parameter(torch.zeros(out_features)) if residual_gate else None

    def _spatial(self, hidden, edge_index):
        """공간 계층을 차례로 적용한다. 마지막 층 뒤에는 활성화를 두지 않는다."""
        last_layer = len(self.gnns) - 1
        if self.spatial_layer == "gcn":
            for layer, gnn in enumerate(self.gnns):
                hidden = gnn(hidden, edge_index)
                if layer < last_layer:
                    hidden = self.activation(hidden)
                    if self.dropout_layer is not None:
                        hidden = self.dropout_layer(hidden)
            return hidden
        # GAT 는 배치 차원을 받지 못하므로 시각별로 나눠 적용한다.
        outputs = []
        for sample in range(hidden.shape[0]):
            sample_hidden = hidden[sample]
            for layer, gnn in enumerate(self.gnns):
                sample_hidden = gnn(sample_hidden, edge_index)
                if layer < last_layer:
                    sample_hidden = self.activation(sample_hidden)
            outputs.append(sample_hidden)
        return torch.stack(outputs)

    def forward(self, inputs, edge_index, slot=None, future_mask=None):
        """
        inputs      : 정규화된 입력 텐서. 축 순서는 샘플, 링크, 인터벌, 특성
        edge_index  : 링크 연결 그래프
        slot        : 샘플별 시간 슬롯 번호. 슬롯 임베딩을 쓸 때만 필요하다
        future_mask : 샘플별, 예측 인터벌별 0/1 마스크. 0 인 칸의 출력을 0 으로 만든다

        반환값은 정규화 단위의 예측값이고, 축 순서는 샘플, 링크, 예측 인터벌, 특성이다.
        """
        batch_size, n_nodes, n_steps, n_features = inputs.shape

        hidden = inputs.permute(0, 1, 3, 2).reshape(batch_size * n_nodes, n_features, n_steps)
        hidden = self.activation(self.tconv1(hidden))
        channels = hidden.shape[1]
        hidden = hidden.reshape(batch_size, n_nodes, channels, n_steps)

        if self.node_emb is not None:
            node_ids = torch.arange(n_nodes, device=inputs.device)
            node_embedding = self.node_emb(node_ids).unsqueeze(0).unsqueeze(-1)
            node_embedding = node_embedding.expand(batch_size, n_nodes,
                                                   node_embedding.shape[2], n_steps)
            hidden = torch.cat([hidden, node_embedding], dim=2)

        if self.slot_emb is not None and slot is not None:
            slot_embedding = self.slot_emb(slot).unsqueeze(1).unsqueeze(-1)
            slot_embedding = slot_embedding.expand(batch_size, n_nodes,
                                                   slot_embedding.shape[2], n_steps)
            hidden = torch.cat([hidden, slot_embedding], dim=2)

        channels = hidden.shape[2]
        hidden = hidden.permute(0, 3, 1, 2).reshape(batch_size * n_steps, n_nodes, channels)
        hidden = self._spatial(hidden, edge_index)
        hidden = hidden.reshape(batch_size, n_steps, n_nodes, -1).permute(0, 2, 3, 1)

        channels = hidden.shape[2]
        hidden = hidden.reshape(batch_size * n_nodes, channels, n_steps)
        hidden = self.tconv2(hidden)
        hidden = hidden.reshape(batch_size, n_nodes, -1)

        output = self.out(hidden).reshape(batch_size, n_nodes, self.horizon_steps,
                                          self.out_features)
        if self.alpha is not None:
            # 교통 특성 채널만 더한다. 통제 조건을 교통량 예측에 더하면 안 된다.
            last_observation = inputs[:, :, -1:, :self.out_features]
            output = output + self.alpha.view(1, 1, 1, -1) * last_observation
        if future_mask is not None:
            # 통제 개시 전 예측 인터벌은 정답이 정확히 0 이다
            output = output * future_mask.view(future_mask.shape[0], 1, future_mask.shape[1], 1)
        return output


def build_stgcn(in_features, out_features, n_nodes, n_slots, device=None, **overrides):
    """config.py 의 모델 설정으로 STGCN 을 만든다.

    overrides 로 넘긴 인자는 config 값 대신 쓴다. 체크포인트에서 읽은 구조로
    모델을 다시 만들 때 쓴다.
    """
    import config

    settings = dict(hidden_channels=config.HIDDEN_CHANNELS,
                    spatial_layer=config.SPATIAL_LAYER,
                    temporal_channels=config.TEMPORAL_CHANNELS,
                    gnn_layers=config.GNN_LAYERS,
                    n_nodes=n_nodes,
                    node_embedding_dim=config.NODE_EMBEDDING_DIM,
                    zero_init_output=config.ZERO_INIT_OUTPUT,
                    residual_gate=config.RESIDUAL_GATE,
                    n_slots=n_slots,
                    slot_embedding_dim=config.SLOT_EMBEDDING_DIM,
                    dropout=config.DROPOUT)
    settings.update(overrides)
    model = STGCN(config.INPUT_STEPS, config.HORIZON_STEPS, in_features, out_features,
                  **settings)
    if device is not None:
        model = model.to(device)
    return model
