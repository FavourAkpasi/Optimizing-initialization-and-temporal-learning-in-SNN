"""The frozen spiking reservoir: LIF neurons with fixed generated weights.

Nothing in here is trained. The reservoir turns each input sequence into one
spike count per neuron (rate coding); a linear readout fitted on those counts
does the classification (see `edgesnn.readout`).

One timestep of the LIF neuron (the ONLY copy of the dynamics in the code):

    H_t = leak * V_{t-1} + W_in x_t + W_res S_{t-1}     integrate
    S_t = 1 if H_t >= threshold else 0                  fire
    V_t = H_t - threshold * S_t                         reset by subtraction

The recurrent term uses the previous binary spike vector S_{t-1}, never the
voltage: neurons communicate through spikes only. At t = 0 the voltages and
spikes are all zero.

Orientation: W_res[i, j] is the weight of the connection j -> i, so neuron i
receives sum_j W_res[i, j] * S_j.
"""

import torch


def lif_step(v_prev, s_prev, input_current, w_res, leak, threshold):
    """One LIF timestep for a batch.

    v_prev, s_prev:  (B, N) voltages and spikes from the previous step
    input_current:   (B, N) W_in * x_t for this step
    w_res:           (N, N) recurrent weights, W_res[i, j] = j -> i
    Returns (v, s), both (B, N).
    """
    h = leak * v_prev + input_current + s_prev @ w_res.T
    s = (h >= threshold).to(h.dtype)
    v = h - threshold * s
    return v, s


class FrozenReservoir:
    """A generated reservoir (`edgesnn.generators.Reservoir`) plus the neuron
    parameters, ready to turn sequences into spike counts."""

    def __init__(self, reservoir, leak, threshold, device="cpu"):
        self.reservoir = reservoir
        self.leak = float(leak)
        self.threshold = float(threshold)
        self.device = torch.device(device)
        self.w_in = reservoir.w_in.to(self.device).view(-1)   # (N,)
        self.w_res = reservoir.w_res.to(self.device)          # (N, N)

    @property
    def n(self):
        return self.w_res.shape[0]

    @torch.no_grad()
    def spike_counts(self, x, batch_size=1024):
        """Run every sequence through the reservoir.

        x: (num_sequences, T) univariate sequences.
        Returns (counts, firing_rate):
            counts       (num_sequences, N) float32, spikes per neuron
            firing_rate  float, spikes / (num_sequences * N * T), i.e. the
                         average probability that a neuron spikes in a timestep
        """
        x = torch.as_tensor(x, dtype=torch.float32)
        num_sequences, seq_len = x.shape
        out = []
        for start in range(0, num_sequences, batch_size):
            xb = x[start:start + batch_size].to(self.device)
            b = xb.shape[0]
            v = torch.zeros(b, self.n, device=self.device)
            s = torch.zeros(b, self.n, device=self.device)
            counts = torch.zeros(b, self.n, device=self.device)
            for t in range(seq_len):
                input_current = xb[:, t:t + 1] * self.w_in      # (b, N)
                v, s = lif_step(v, s, input_current, self.w_res,
                                self.leak, self.threshold)
                counts += s
            out.append(counts.cpu())
        counts = torch.cat(out)
        firing_rate = counts.sum().item() / (num_sequences * self.n * seq_len)
        return counts, firing_rate
