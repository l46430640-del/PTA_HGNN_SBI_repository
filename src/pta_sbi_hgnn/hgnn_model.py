from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class HGNNBatch:
    pair_features: torch.Tensor
    edge_features: torch.Tensor
    node_features: torch.Tensor
    global_features: torch.Tensor | None = None
    background_pair_features: torch.Tensor | None = None
    anisotropy_features: torch.Tensor | None = None
    angular_pair_features: torch.Tensor | None = None
    angular_mode_features: torch.Tensor | None = None
    angular_conditioning_features: torch.Tensor | None = None
    directional_mode_features: torch.Tensor | None = None
    residual_node_features: torch.Tensor | None = None
    residual_native_series: torch.Tensor | None = None


class EdgeMessageBlock(nn.Module):
    def __init__(self, hidden_dim: int, edge_input_dim: int) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_state: torch.Tensor, edge_attr: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        sender = node_state[:, edge_index[:, 0], :]
        receiver = node_state[:, edge_index[:, 1], :]
        messages = self.edge_mlp(torch.cat([sender, receiver, edge_attr], dim=-1))

        batch_size, n_nodes, hidden_dim = node_state.shape
        aggregated = node_state.new_zeros((batch_size, n_nodes, hidden_dim))
        aggregated.index_add_(1, edge_index[:, 0], messages)
        aggregated.index_add_(1, edge_index[:, 1], messages)

        degree = node_state.new_zeros((n_nodes,))
        ones = node_state.new_ones((edge_index.shape[0],))
        degree.index_add_(0, edge_index[:, 0], ones)
        degree.index_add_(0, edge_index[:, 1], ones)
        aggregated = aggregated / degree.clamp_min(1.0).view(1, n_nodes, 1)

        updated = self.node_mlp(torch.cat([node_state, aggregated], dim=-1))
        return self.norm(node_state + updated)


class AngularModeInteractionBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        attn_output, _ = self.attn(state, state, state, need_weights=False)
        state = self.attn_norm(state + attn_output)
        ffn_output = self.ffn(state)
        return self.ffn_norm(state + ffn_output)


class HGNNEncoder(nn.Module):
    def __init__(
        self,
        *,
        node_feature_dim: int,
        pair_feature_dim: int,
        static_edge_feature_dim: int,
        global_feature_dim: int,
        background_pair_feature_dim: int,
        anisotropy_feature_dim: int,
        angular_pair_feature_dim: int,
        angular_mode_feature_dim: int,
        directional_mode_feature_dim: int,
        residual_node_feature_dim: int,
        residual_native_channels: int,
        hidden_dim: int,
        num_message_passing_steps: int,
        angular_conditioning_dim: int = 0,
        angular_conditioning_mode: str = "none",
    ) -> None:
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.total_edge_encoder = nn.Sequential(
            nn.Linear(pair_feature_dim + static_edge_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.background_edge_encoder = None
        if background_pair_feature_dim > 0:
            self.background_edge_encoder = nn.Sequential(
                nn.Linear(background_pair_feature_dim + static_edge_feature_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        self.blocks = nn.ModuleList(
            [EdgeMessageBlock(hidden_dim=hidden_dim, edge_input_dim=hidden_dim) for _ in range(num_message_passing_steps)]
        )
        self.global_encoder = None
        self.anisotropy_encoder = None
        self.angular_encoder = None
        self.angular_mode_encoder = None
        self.angular_mode_interaction = None
        self.angular_mode_frequency_embedding = None
        self.angular_conditioning_projection = None
        self.directional_mode_encoder = None
        self.directional_mode_interaction = None
        self.directional_mode_frequency_embedding = None
        self.residual_node_encoder = None
        self.residual_native_encoder = None
        self.residual_native_projection = None
        self.residual_native_spectral_projection = None
        if angular_conditioning_mode not in {"none", "angular_systematics_film_v1"}:
            raise ValueError(f"Unsupported angular_conditioning_mode: {angular_conditioning_mode}")
        embedding_dim = hidden_dim * 2
        if global_feature_dim > 0:
            self.global_encoder = nn.Sequential(
                nn.Linear(global_feature_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            embedding_dim += hidden_dim
        if anisotropy_feature_dim > 0:
            self.anisotropy_encoder = nn.Sequential(
                nn.Linear(anisotropy_feature_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            embedding_dim += hidden_dim
        if angular_pair_feature_dim > 0:
            self.angular_encoder = nn.Sequential(
                nn.Linear(angular_pair_feature_dim + static_edge_feature_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            embedding_dim += hidden_dim * 2
        if angular_mode_feature_dim > 0:
            self.angular_mode_encoder = nn.Sequential(
                nn.Linear(angular_mode_feature_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            self.angular_mode_interaction = AngularModeInteractionBlock(hidden_dim=hidden_dim)
            self.angular_mode_frequency_embedding = nn.Parameter(torch.zeros(16, hidden_dim))
            if angular_conditioning_mode == "angular_systematics_film_v1":
                if angular_conditioning_dim <= 0:
                    raise ValueError("angular_systematics_film_v1 requires angular_conditioning_dim > 0.")
                self.angular_conditioning_projection = nn.Sequential(
                    nn.Linear(angular_conditioning_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim * 2),
                )
            embedding_dim += hidden_dim * 2
        if directional_mode_feature_dim > 0:
            self.directional_mode_encoder = nn.Sequential(
                nn.Linear(directional_mode_feature_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            self.directional_mode_interaction = AngularModeInteractionBlock(hidden_dim=hidden_dim)
            self.directional_mode_frequency_embedding = nn.Parameter(torch.zeros(16, hidden_dim))
            embedding_dim += hidden_dim * 2
        if residual_node_feature_dim > 0:
            self.residual_node_encoder = nn.Sequential(
                nn.Linear(residual_node_feature_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            embedding_dim += hidden_dim * 2
        if residual_native_channels > 0:
            self.residual_native_encoder = nn.Sequential(
                nn.Conv1d(residual_native_channels, hidden_dim, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
                nn.GELU(),
            )
            self.residual_native_projection = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.GELU(),
            )
            self.residual_native_spectral_projection = nn.Sequential(
                nn.Linear(residual_native_channels * 4 + 4, hidden_dim),
                nn.GELU(),
            )
            embedding_dim += hidden_dim * 2
        self.embedding_dim = embedding_dim

    def encode_components(self, batch: HGNNBatch, edge_index: torch.Tensor) -> dict[str, torch.Tensor]:
        node_state = self.node_encoder(batch.node_features)

        total_edge_attr = self.total_edge_encoder(torch.cat([batch.pair_features, batch.edge_features], dim=-1))
        edge_attr = total_edge_attr
        if self.background_edge_encoder is not None and batch.background_pair_features is not None:
            background_edge_attr = self.background_edge_encoder(
                torch.cat([batch.background_pair_features, batch.edge_features], dim=-1)
            )
            edge_attr = total_edge_attr + background_edge_attr

        for block in self.blocks:
            node_state = block(node_state, edge_attr, edge_index)

        components: dict[str, torch.Tensor] = {
            "graph": torch.cat([torch.mean(node_state, dim=1), torch.amax(node_state, dim=1)], dim=-1)
        }
        if self.global_encoder is not None and batch.global_features is not None:
            components["global"] = self.global_encoder(batch.global_features)
        if self.anisotropy_encoder is not None and batch.anisotropy_features is not None:
            components["anisotropy"] = self.anisotropy_encoder(batch.anisotropy_features)
        if self.angular_encoder is not None and batch.angular_pair_features is not None:
            angular_state = self.angular_encoder(torch.cat([batch.angular_pair_features, batch.edge_features], dim=-1))
            components["angular_pair"] = torch.cat([torch.mean(angular_state, dim=1), torch.amax(angular_state, dim=1)], dim=-1)
        if self.angular_mode_encoder is not None and batch.angular_mode_features is not None:
            angular_mode_state = self.angular_mode_encoder(batch.angular_mode_features)
            n_frequency = angular_mode_state.shape[1]
            angular_mode_state = angular_mode_state + self.angular_mode_frequency_embedding[:n_frequency].unsqueeze(0)
            angular_mode_state = self.angular_mode_interaction(angular_mode_state)
            if self.angular_conditioning_projection is not None and batch.angular_conditioning_features is not None:
                scale_shift = self.angular_conditioning_projection(batch.angular_conditioning_features)
                scale, shift = torch.chunk(scale_shift, 2, dim=-1)
                angular_mode_state = angular_mode_state * (1.0 + 0.25 * torch.tanh(scale).unsqueeze(1))
                angular_mode_state = angular_mode_state + 0.25 * torch.tanh(shift).unsqueeze(1)
            components["angular_mode"] = torch.cat(
                [torch.mean(angular_mode_state, dim=1), torch.amax(angular_mode_state, dim=1)],
                dim=-1,
            )
        if self.directional_mode_encoder is not None and batch.directional_mode_features is not None:
            directional_mode_state = self.directional_mode_encoder(batch.directional_mode_features)
            n_frequency = directional_mode_state.shape[1]
            directional_mode_state = directional_mode_state + self.directional_mode_frequency_embedding[:n_frequency].unsqueeze(0)
            directional_mode_state = self.directional_mode_interaction(directional_mode_state)
            components["directional_mode"] = torch.cat(
                [torch.mean(directional_mode_state, dim=1), torch.amax(directional_mode_state, dim=1)],
                dim=-1,
            )
        if self.residual_node_encoder is not None and batch.residual_node_features is not None:
            residual_node_state = self.residual_node_encoder(batch.residual_node_features)
            components["residual"] = torch.cat(
                [torch.mean(residual_node_state, dim=1), torch.amax(residual_node_state, dim=1)],
                dim=-1,
            )
        if self.residual_native_encoder is not None and self.residual_native_projection is not None and batch.residual_native_series is not None:
            batch_size, n_nodes, sequence_length, n_channels = batch.residual_native_series.shape
            native_series = batch.residual_native_series.reshape(batch_size * n_nodes, sequence_length, n_channels)
            time_state = self.residual_native_encoder(native_series.permute(0, 2, 1))
            time_summary = torch.cat([torch.mean(time_state, dim=-1), torch.amax(time_state, dim=-1)], dim=-1)

            spectrum = torch.abs(torch.fft.rfft(native_series, dim=1))
            usable = spectrum[:, 1:, :]
            if usable.shape[1] == 0:
                band_summary = native_series.new_zeros((native_series.shape[0], n_channels * 4))
            else:
                band_edges = torch.linspace(
                    0,
                    usable.shape[1],
                    steps=5,
                    device=usable.device,
                ).round().long()
                band_features = []
                for band_index in range(4):
                    start = int(band_edges[band_index].item())
                    stop = int(band_edges[band_index + 1].item())
                    if stop <= start:
                        band_mean = usable.new_zeros((usable.shape[0], usable.shape[2]))
                    else:
                        band_mean = torch.mean(usable[:, start:stop, :], dim=1)
                    band_features.append(band_mean)
                band_summary = torch.cat(band_features, dim=-1)

            raw_series = native_series[:, :, 0]
            common_series = native_series[:, :, min(3, n_channels - 1)]
            raw_centered = raw_series - torch.mean(raw_series, dim=1, keepdim=True)
            common_centered = common_series - torch.mean(common_series, dim=1, keepdim=True)
            raw_std = torch.sqrt(torch.mean(raw_centered.square(), dim=1, keepdim=True).clamp_min(1.0e-12))
            common_std = torch.sqrt(torch.mean(common_centered.square(), dim=1, keepdim=True).clamp_min(1.0e-12))
            common_corr = torch.mean(raw_centered * common_centered, dim=1, keepdim=True) / (raw_std * common_std)
            common_removed = raw_series - common_series
            common_removed_rms = torch.sqrt(torch.mean(common_removed.square(), dim=1, keepdim=True).clamp_min(1.0e-12))
            common_ratio = torch.log10(common_std / common_removed_rms)
            high_series = native_series[:, :, min(2, n_channels - 1)]
            coherence_summary = torch.cat(
                [
                    common_corr,
                    common_ratio,
                    torch.sqrt(torch.mean(high_series.square(), dim=1, keepdim=True).clamp_min(1.0e-12)),
                    torch.sqrt(torch.mean(raw_series.square(), dim=1, keepdim=True).clamp_min(1.0e-12)),
                ],
                dim=-1,
            )

            spectral_input = torch.cat([band_summary, coherence_summary], dim=-1)
            spectral_summary = self.residual_native_spectral_projection(spectral_input)
            native_state = self.residual_native_projection(torch.cat([time_summary, spectral_summary], dim=-1)).reshape(batch_size, n_nodes, -1)
            components["residual_native"] = torch.cat(
                [torch.mean(native_state, dim=1), torch.amax(native_state, dim=1)],
                dim=-1,
            )
        return components

    def encode(self, batch: HGNNBatch, edge_index: torch.Tensor) -> torch.Tensor:
        components = self.encode_components(batch, edge_index)
        readout_inputs = [components["graph"]]
        for key in ("global", "anisotropy", "angular_pair", "angular_mode", "directional_mode", "residual", "residual_native"):
            if key in components:
                readout_inputs.append(components[key])
        return torch.cat(readout_inputs, dim=-1)

    def forward(self, batch: HGNNBatch, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encode(batch, edge_index)


class HGNNRegressor(nn.Module):
    def __init__(
        self,
        *,
        node_feature_dim: int,
        pair_feature_dim: int,
        static_edge_feature_dim: int,
        global_feature_dim: int,
        background_pair_feature_dim: int,
        anisotropy_feature_dim: int,
        angular_pair_feature_dim: int,
        angular_mode_feature_dim: int,
        directional_mode_feature_dim: int,
        residual_node_feature_dim: int,
        residual_native_channels: int,
        hidden_dim: int,
        num_message_passing_steps: int,
        output_dim: int,
        angular_conditioning_dim: int = 0,
        angular_conditioning_mode: str = "none",
    ) -> None:
        super().__init__()
        self.encoder = HGNNEncoder(
            node_feature_dim=node_feature_dim,
            pair_feature_dim=pair_feature_dim,
            static_edge_feature_dim=static_edge_feature_dim,
            global_feature_dim=global_feature_dim,
            background_pair_feature_dim=background_pair_feature_dim,
            anisotropy_feature_dim=anisotropy_feature_dim,
            angular_pair_feature_dim=angular_pair_feature_dim,
            angular_mode_feature_dim=angular_mode_feature_dim,
            angular_conditioning_dim=angular_conditioning_dim,
            angular_conditioning_mode=angular_conditioning_mode,
            directional_mode_feature_dim=directional_mode_feature_dim,
            residual_node_feature_dim=residual_node_feature_dim,
            residual_native_channels=residual_native_channels,
            hidden_dim=hidden_dim,
            num_message_passing_steps=num_message_passing_steps,
        )
        self.readout = nn.Sequential(
            nn.Linear(self.encoder.embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def encode(self, batch: HGNNBatch, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder.encode(batch, edge_index)

    def forward(self, batch: HGNNBatch, edge_index: torch.Tensor) -> torch.Tensor:
        return self.readout(self.encode(batch, edge_index))
