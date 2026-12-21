#pragma once

struct Parameters;
struct TanhLayer;
struct Buffers;

void InitParameters(Parameters &params, unsigned seed);
void ForwardLinear1(const Parameters &params, const float *d_x, float *d_z,
                    int batch);
void ForwardTanh(const TanhLayer &layer, const float *d_z, float *d_h,
                 int batch);
void ForwardLinear2(const Parameters &params, const float *d_h,
                    float *d_prediction, int batch);

// d_partial needs ceil(batch / reduce_threads) floats, d_loss needs one.
void ReduceMean(const float *d_input, float *d_partial, float *d_loss,
                int batch);
void ComputeMse(const float *d_prediction, const float *d_target,
                float *d_errors, float *d_grad_y, float *d_partial,
                float *d_loss, int batch);

void Forward(const Parameters &p, const TanhLayer &layer, Buffers &buf,
             const float *d_x, int n);
void Backward(const Parameters &p, const TanhLayer &layer, Buffers &buf,
              const float *d_x, Parameters &grad, int n);
void Update(Parameters &p, const Parameters &grad, float lr);
