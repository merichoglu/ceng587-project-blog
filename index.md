---
layout: default
title: "Real-Time Reinhard Tone Mapping in CUDA"
---

### Introduction

In this blog post, I'm going to present my CENG587 term project, a real-time CUDA implementation of Reinhard et al.'s photographic tone reproduction operator (2002) [1] for 1080p HDR video, with a temporal extension that removes the flicker the operator causes on video. The code is on GitHub at [merichoglu/reinhard_tm_cuda](https://github.com/merichoglu/reinhard_tm_cuda).

An HDR video frame stores linear light across several orders of magnitude, from deep shadows below 0.01 cd/m² (candela per square meter, the unit of luminance, also called nits) to light sources above 1000 cd/m². The HDR clips in this project are stored with the PQ (perceptual quantizer) transfer function of the BT.2100 standard [7]. PQ maps absolute luminance from 0 to 10000 cd/m² to code values whose steps are roughly equally visible to the eye, so a decoded pixel tells us how much light the scene emitted. A standard display only shows about 100 to 300 cd/m² with 8 bits per channel, so the frame cannot be shown without a tone mapping operator (TMO) that compresses it into this range. Reinhard's operator was designed for still images. It computes an exposure from each image's own statistics, so running it frame by frame on video makes the exposure jump whenever the scene statistics jump. A welding arc, a strobe or a firework changes the log-average luminance of the whole frame, and every static object in the scene gets darker or brighter with it. This effect is called flicker or exposure pumping, and it is one of the main temporal artifacts of video tone mapping [2, 3].

The project has three parts. First, I implemented the global and local (dodging-and-burning) versions of the operator on the CPU as a C++17 reference and on the GPU with CUDA. Second, I added temporal stabilization to both versions. Third, I measured runtime, exposure jitter and, following a suggestion by Prof. Alan Chalmers after my presentation, the perceptual visibility of the smoothing with the ColorVideoVDP metric [4].

### Algorithm and Sources

#### Photographic Tone Reproduction for Digital Images by Reinhard et al. (2002) [1]

Reinhard's operator borrows its ideas from film photography. A photographer picks an exposure so that the average of the scene lands on middle gray, and then the film's response curve compresses the highlights smoothly instead of clipping them. The global operator does the same in three steps.

First, it measures how bright the scene is on average with the log-average luminance of frame $$t$$ over its $$N$$ pixels. This is the geometric mean of the luminance, which a few very bright pixels (a lamp, the sun) cannot pull up the way they would pull up an arithmetic mean. $$\delta$$ is a small constant that avoids $$\ln 0$$ on black pixels.

$$\ell_t = \frac{1}{N} \sum_{x,y} \ln\left(\delta + L_w(x,y)\right), \qquad \bar{L}_w = e^{\ell_t}$$

Second, it scales the world luminance $$L_w$$ like a camera exposure, so that the log-average lands on the key value $$a$$. The default $$a = 0.18$$ corresponds to the 18% reflectance of a photographer's gray card, and a lower key such as 0.09 keeps a night scene looking dark. Third, it compresses the scaled luminance $$L$$ with a curve that leaves dark values almost unchanged ($$L_d \approx L$$ for small $$L$$) and squeezes bright values toward 1. $$L_{\mathrm{white}}$$ is the smallest luminance that maps to pure white ("burns out"), and I set it to the brightest scaled pixel of the frame, so nothing clips except that pixel.

$$L = \frac{a}{\bar{L}_w} L_w, \qquad L_d = \frac{L \left(1 + L / L_{\mathrm{white}}^2\right)}{1 + L}, \qquad L_{\mathrm{white}} = \max L$$

Finally, the operator works on luminance only, so color is restored from each pixel's original color ratios $$C_w / L_w$$ (for each channel $$C \in \{R, G, B\}$$). The exponent $$s = 0.8$$ slightly desaturates the result, because compressing luminance alone makes colors look too strong. The display values are then encoded with the standard sRGB curve to 8 bits.

$$C_d = \left(\frac{C_w}{L_w}\right)^{s} L_d$$

The global curve compresses every pixel by the same rule, so a bright window and a dark wall next to it both lose local contrast. In the darkroom, photographers fix this by dodging (holding back light from a region of the print to keep it bright) and burning (adding light to a region to darken it). Reinhard's local operator automates this by compressing each pixel relative to the average luminance of its own neighborhood instead of the whole frame. The difficulty is choosing the neighborhood size. If it is too large and crosses a strong edge, the bright side leaks into the average of the dark side, and a dark or bright halo appears along the edge.

So the operator blurs the scaled luminance with Gaussian kernels at increasing scales and measures, at each scale, how different a small center blur is from a slightly larger surround blur.

$$V(x, y, s) = \frac{V_1(x, y, s) - V_2(x, y, s)}{2^{\phi} a / s^2 + V_1(x, y, s)}$$

$$V_1$$ and $$V_2$$ are Gaussian blurs of $$L$$ with widths $$\alpha_1 s$$ and $$\alpha_2 s$$, $$\alpha_2 = 1.6\,\alpha_1$$, and $$\phi = 8$$ is a sharpening parameter. The term $$2^{\phi} a / s^2$$ keeps the ratio stable in very dark regions. When the center and the surround agree ($$V \approx 0$$), the neighborhood is smooth. When they differ, the surround has reached an edge. For each pixel, the operator starts from the smallest scale and keeps the largest scale $$s_m$$ with $$\lvert V(x, y, s_m) \rvert < \varepsilon$$ ($$\varepsilon = 0.05$$), which is the largest neighborhood that does not cross a strong edge. It then divides by that local average instead of a global one.

$$L_d(x, y) = \frac{L(x, y)}{1 + V_1(x, y, s_m(x, y))}$$

I use 9 scales that grow by a factor of 1.6 from $$\sigma_0 = 0.35$$ pixels, as in the paper. Because $$\alpha_2 = 1.6\,\alpha_1$$, the $$V_2$$ blur of one scale is the $$V_1$$ blur of the next, so only 9 blurs are needed per frame.

#### Temporal Stabilization of the Global Operator

Figure 1 shows why the per-frame operator fails on video. On the welding clip, $$\bar{L}_w$$ is flat for the first 88 frames and then jumps 4x to 7x on every arc flash. Because the exposure divides by $$\bar{L}_w$$, every flash darkens the dark workshop walls around the welder, although nothing about the walls changes.

![Raw log-average luminance on the welding clip](blog_figs/welding_exposure_pumping.png)

**Figure 1:** *Raw per-frame log-average luminance $$\bar{L}_w$$ of the welding clip over 240 frames. The shaded region marks the frames after the arc starts, where single frames spike 4x to 7x above their neighbors.*

To remove the pumping, I smooth the log-average with an exponential moving average (EMA) in log space, so that equal brightness ratios count the same in both directions. The coefficient comes from a time constant $$\tau$$ in seconds and the frame interval $$\Delta t = 1/\mathrm{fps}$$, so the smoothing time does not depend on the frame rate.

$$\tilde{\ell}_t = \beta\,\tilde{\ell}_{t-1} + (1 - \beta)\,\ell_t, \qquad \beta = e^{-\Delta t / \tau}, \qquad L = \frac{a}{e^{\tilde{\ell}_t}} L_w$$

Unrolling the recursion shows what the filter does. The smoothed value is a weighted average of all past frames, where the frame $$k$$ steps back has weight $$(1 - \beta)\beta^k$$, so older frames count less and less. With $$\tau = 0.5$$ s at 24 FPS, $$\beta = e^{-1/12} \approx 0.92$$. Each new frame moves the exposure 8 percent toward its own value, the average effectively spans the last 12 to 13 frames (about half a second), and after a lasting brightness change the exposure has covered 63 percent of the change after 0.5 s. A single bright frame that raises $$\ell$$ by $$\Delta$$ moves the exposure by only $$0.08\,\Delta$$. A much smaller $$\tau$$ would let flicker through, and a much larger $$\tau$$ would make slow lighting changes look laggy. I did not tune $$\tau$$. It stayed at the default of 0.5 s for every experiment.

The white point would still pump if it followed the brightest pixel of every frame, so it is smoothed with the same $$\beta$$ (on linear values, because it is not a log quantity).

$$\tilde{L}_{\mathrm{white},t} = \beta\,\tilde{L}_{\mathrm{white},t-1} + (1 - \beta) \max L$$

A real scene cut needs the opposite behavior. The new scene should get its own exposure at once instead of fading in over half a second. So if a frame is more than $$e \approx 2.7$$ times brighter or darker than the smoothed exposure, both filters restart from that frame.

$$\text{if } \lvert \ell_t - \tilde{\ell}_{t-1} \rvert > 1.0: \qquad \tilde{\ell}_t = \ell_t, \qquad \tilde{L}_{\mathrm{white},t} = \max L$$

This test handles scene cuts with no delay, but a very strong strobe can also trigger it by mistake. The 1.0 threshold is also an untuned default.

#### Temporal Stabilization of the Local Operator

The local operator gets the same exposure smoothing, but it also has a per-pixel source of flicker. The selected scale $$s_m$$ is a discrete choice, so a small change in a pixel's neighborhood can make it jump from one scale to the next between frames. I made two changes for the temporal local mode. First, the scale choice blends continuously between the last scale that passes the $$\varepsilon$$ test and the first one that fails it, using where $$\lvert V \rvert$$ crosses $$\varepsilon$$. Second, the selected local average $$V_1^*$$ is smoothed over time at every pixel, with a weight that drops when the pixel itself changes.

$$V_{1,t}^*(x,y) \leftarrow \alpha_t\,V_{1,t-1}^*(x,y) + (1 - \alpha_t)\,V_{1,t}^*(x,y), \qquad \alpha_t = \beta \exp\left(-\frac{d^2}{2 \cdot 0.25^2}\right)$$

Here $$d = \lvert \ln(\delta + L_t) - \ln(\delta + L_{t-1}) \rvert$$ is the change in log luminance at that pixel. A static pixel gets the full temporal smoothing, while a pixel on a moving edge gets almost none, which prevents ghost trails behind moving objects.

This gives four modes, which the rest of the post compares.

**Table 1:** *The four tone mapping modes of the implementation.*

| Mode | Spatial operator | Temporal behavior |
| --- | --- | --- |
| 0 | Global | Each frame on its own |
| 1 | Global | Log-space EMA on exposure and white point, reset on scene cuts |
| 2 | Local (dodging and burning) | Each frame on its own |
| 3 | Local (dodging and burning) | Mode 1 smoothing, continuous scale blend and motion-weighted per-pixel smoothing of $$V_1^*$$ |

### CUDA Implementation

The CPU reference is a single-threaded C++17 implementation, and the CUDA version shares its math so the two can be compared pixel by pixel.

![CUDA pipeline for one frame](blog_figs/cuda_pipeline.png)

**Figure 2:** *CUDA pipeline for one 1920x1080 frame in the global modes. Red boxes are GPU kernels, the blue box runs on the CPU and gray boxes are PCIe copies between host and GPU memory. The blue loop is the exposure state that the CPU keeps between frames.*

For the global modes, each frame goes through five steps (Figure 2). The float32 RGB frame (24.9 MB) is copied to the GPU, and a reduction kernel with 256 blocks computes partial log-sums in double precision and the maximum luminance in shared memory. The 256 partial results are copied back, and the CPU sums them and runs the exposure update. This step is only a few scalar operations (two exponentials, a comparison and the two EMAs), so a GPU kernel would only add launch overhead. A second kernel then applies the burn-out curve, the color restoration and the sRGB encoding with one thread per pixel, and only the 8-bit result (6.2 MB) is copied back.

The local modes add a Gaussian pyramid on the GPU. Each of the 9 scales is a separable blur, with a horizontal and a vertical kernel that tile the image in shared memory and read the filter weights from constant memory. A final per-pixel kernel runs the scale selection, the continuous blend and the temporal smoothing of $$V_1^*$$, keeping the previous frame's luminance and $$V_1^*$$ in GPU memory.

All GPU buffers are allocated once per video instead of once per frame, because `cudaMalloc` would otherwise dominate the frame time.

### Difficulties I Faced

The first difficulty was making the GPU output match the CPU reference. A parallel float sum over 2 million pixels depends on the order of the additions, and since the exposure divides by $$e^{\ell_t}$$, a small drift in the log-sum changes every pixel. I avoided this from the start with per-block partial sums in double precision and a fixed-order final sum of the 256 partial results on the host. The remaining mismatch came from the GPU compiler fusing multiplications and additions into fused multiply-add (FMA) instructions, which round differently from the CPU, so I compile with `--fmad=false`. I also had to point `nvcc` at `g++-10` as its host compiler on the lab computer. After these changes, the CPU and CUDA outputs differ by at most 1 of 255 levels in the benchmark on every clip.

The second difficulty was the lab computer's 5 GB disk quota. A 240-frame clip arrives as 16-bit TIFF frames of 12.4 MB each, so one clip is about 3 GB before conversion. I wrote the experiments as a download, test and delete loop. Each clip is downloaded, packed into a 10-bit ProRes file, evaluated in all modes and deleted before the next one starts.

The third difficulty was measuring flicker at all. My first metric was the mean pixel delta, the mean absolute change of the 8-bit output luma ($$0.2126 R + 0.7152 G + 0.0722 B$$) between consecutive frames, and it rose slightly on the flashing clips after smoothing (from 7.78 to 8.77 on the welding clip). Smoothing does not make the video worse there. The per-frame operator darkens the whole frame on every flash, which partly cancels the flash itself, while the smoothed version keeps the background steady and lets the arc flash at full brightness. A full-frame pixel difference cannot tell these two cases apart, which is why I switched to the exposure jitter metric below and then to a perceptual metric.

### Experiments and Results

I evaluated all four modes on five 240-frame segments (10 s at 24 FPS, 1920x1080) of graded HDR video in BT.2100 PQ with BT.2020 primaries [5, 6, 7]. Four clips come from HdM-HDR-2014 (`beerfest_lightshow_01`, `carousel_fireworks_06`, `fireplace_01` and `smith_welding`) and one from HdM-HDR-2023 (VideoDisco, frames 190000 to 190239). The PQ signal is decoded to absolute luminance and converted from BT.2020 to BT.709 before tone mapping. The welding, carousel and beerfest clips are night scenes, so they use $$a = 0.09$$, and the other two use $$a = 0.18$$.

The whole experiment runs from the repository with two commands.

```bash
bash scripts/run_experiments.sh                                  # timing, jitter, videos (needs CUDA)
bash scripts/run_vdp.sh smith_welding data/smith_welding.mov 0.09   # ColorVideoVDP, one clip
```

#### Running Times

I measured the running times on a CENG lab computer (İNEK) with an Intel Xeon E-2224 CPU at 3.40 GHz, an NVIDIA Quadro P2200 and 16 GB of RAM. Each CUDA value is the mean over all 240 frames, measured with CUDA events around the whole frame, including both PCIe copies.

**Table 2:** *Mean CUDA frame rate in frames per second (FPS) on each clip, averaged over 240 frames.*

| Clip | Mode 0 | Mode 1 | Mode 2 | Mode 3 |
| --- | --- | --- | --- | --- |
| `beerfest_lightshow_01` | 136.7 | 137.9 | 54.6 | 54.1 |
| `carousel_fireworks_06` | 131.9 | 137.5 | 54.6 | 54.2 |
| `fireplace_01` | 132.8 | 133.7 | 54.1 | 54.6 |
| `hdm_hdr_2023_pq_190000` | 139.1 | 140.0 | 55.5 | 54.9 |
| `smith_welding` | 135.2 | 134.5 | 51.3 | 53.2 |

The global modes run at 132 to 140 FPS (7.1 to 7.6 ms per frame), which is more than five times the 24 FPS video rate. Mode 1 runs at the same speed as Mode 0 because the smoothing only updates two numbers on the CPU. The local modes run at 51.3 to 55.5 FPS (18 to 19.5 ms per frame), still more than twice real time, and the 9 Gaussian blurs take 9.5 to 10.2 ms of that.

![CUDA frame rate of all four modes](blog_figs/fps_modes.png)

**Figure 3:** *Mean CUDA frame rate of the four modes on each clip, from Table 2. The dashed line marks the 24 FPS video rate.*

For the CPU and CUDA comparison, I ran both implementations on the same first 15 frames of each clip in the local temporal mode, which is the most expensive one.

**Table 3:** *Mean time per frame in Mode 3, single-thread CPU against CUDA, over the first 15 frames of each clip.*

| Clip | CPU (ms) | CUDA (ms) | Speedup |
| --- | --- | --- | --- |
| `beerfest_lightshow_01` | 1217.5 | 18.4 | 66.0x |
| `carousel_fireworks_06` | 1207.9 | 18.9 | 63.9x |
| `fireplace_01` | 1237.1 | 18.5 | 66.7x |
| `hdm_hdr_2023_pq_190000` | 1197.4 | 18.1 | 66.3x |
| `smith_welding` | 1267.3 | 18.0 | 70.2x |

The CUDA version is 64x to 70x faster than the single-threaded CPU reference, and the Gaussian pyramid alone is 94x to 103x faster. On the CPU, the local operator runs at about 0.8 FPS, so only the GPU version is usable on video.

#### Exposure Stability

To measure the exposure flicker directly, I define the jitter of a curve $$\ell_t$$ as its mean absolute change between consecutive frames, $$\frac{1}{T} \sum_t \lvert \ell_t - \ell_{t-1} \rvert$$, computed over the frames where the raw $$\ell$$ changes by at most 1.0 (so real scene cuts do not count). I compute it for the raw curve $$\ell_t$$ (which sets the exposure of Mode 0) and the smoothed curve $$\tilde{\ell}_t$$ (which sets the exposure of Mode 1), and report the reduction $$1 - \mathrm{jitter}(\tilde{\ell}) / \mathrm{jitter}(\ell)$$.

![Raw and smoothed log-average luminance](blog_figs/temporal_stability.png)

**Figure 4:** *Raw (blue) and smoothed (red) log-average luminance $$\bar{L}_w$$ over 240 frames on the welding clip (left) and the carousel clip (right). The panel titles give the jitter reduction of the smoothed curve.*

**Table 4:** *Exposure jitter reduction of Mode 1 against Mode 0 on each clip.*

| Clip | Jitter reduction | Notes |
| --- | --- | --- |
| `smith_welding` | 89.7% | Arc flashes after frame 88 |
| `carousel_fireworks_06` | 87.0% | Constant oscillation from the ride lights |
| `fireplace_01` | 64.2% | Slow flame flicker |
| `hdm_hdr_2023_pq_190000` | 49.1% | One real scene cut at frame 213, reset with no delay |
| `beerfest_lightshow_01` | 41.3% | Strong strobes trigger 18 resets |

On the welding clip, the smoothed curve follows the slow rise of the scene brightness and ignores the single-frame arc spikes. On the carousel clip, it removes the constant oscillation from the ride lights. The reduction is smallest on the beerfest clip because its strobes are stronger than the 2.7x reset threshold, so the filter restarts 18 times and lets those strobes through.

#### Perceptual Evaluation with ColorVideoVDP

Exposure jitter only looks at one number per frame, and it cannot say whether a viewer actually sees the difference. After my presentation, Prof. Alan Chalmers suggested measuring how visible the smoothing is with a perceptual metric, which would make the results much stronger. The visual difference predictors (VDPs) of Mantiuk and colleagues are the standard tools for this. Because flicker is a temporal effect, I used the video version, ColorVideoVDP [4].

ColorVideoVDP is a full-reference metric. It takes a test video and a reference video, simulates what a human observer would see on a given display, and predicts how visible the differences between them are. It works in seven stages.

1. A display model turns the pixel values of each video into the absolute light that a specific display emits, $$I = \min\{(L_{\mathrm{peak}} - L_{\mathrm{black}}) E(I_{\mathrm{pixel}}) + L_{\mathrm{black}},\ L_{\mathrm{peak}}\} + L_{\mathrm{refl}}$$, where $$E$$ is the display's transfer function (sRGB or PQ), $$L_{\mathrm{peak}}$$ and $$L_{\mathrm{black}}$$ are its brightest and darkest luminance, and $$L_{\mathrm{refl}}$$ is ambient light reflected from the screen. The display size, resolution and viewing distance give the number of pixels per visual degree, which sets how fine a pattern looks to the eye.
2. The light is converted to an opponent color space with one achromatic (brightness) channel and two color channels (red-green and violet-yellow), which is how the visual system encodes color.
3. Temporal filters split the achromatic channel into a sustained channel, which responds to slow changes, and a transient channel, which responds to fast changes such as flicker. The color channels only get a sustained (low-pass) channel, because the eye is much less sensitive to fast color changes. The filters span about 250 ms.
4. A Laplacian pyramid splits every channel of every frame into spatial frequency bands, measured in cycles per visual degree.
5. Each band's contrast is weighted by a contrast sensitivity function (castleCSF), which models how much contrast the eye needs to see a pattern at a given spatial frequency, temporal frequency, luminance and color. A difference that the eye cannot see at that frequency and light level gets a small weight.
6. Contrast masking reduces the weight of a difference that sits on top of strong texture, because a busy background hides small changes.
7. The per-band differences are pooled with p-norms (which emphasize the largest differences) over pixels, frequency bands, channels and frames, and the result is mapped to a single quality score in JOD.

JOD stands for just-objectionable difference. A score of 10 JOD means the two videos are indistinguishable, and every 1 JOD lower means 75% of observers would pick the reference over the test in a side-by-side comparison. ColorVideoVDP was calibrated on user studies with hundreds of distorted videos and images, including the authors' XR-DAVID dataset [4]. It also produces a per-pixel map of the visible difference, which shows where and when the differences are, although the authors note that the maps are meant for interpretation and were not trained to be exact.

I used ColorVideoVDP in two ways.

- **Fidelity to the HDR source.** The reference is the original HDR video in absolute luminance, shown on a model of a 1500 cd/m² HDR display in a dim room (`standard_hdr_linear`). The test is a mode's 8-bit output, shown on a model of a typical 24-inch 1080p office monitor (`standard_fhd`, 200 cd/m² peak, 1000:1 contrast, 250 lux ambient light, viewed from 0.6 m). This asks how close each tone-mapped video looks to the real HDR scene. The absolute scores are low for every mode, because a 200 cd/m² monitor cannot reproduce a 1500 cd/m² HDR image. Only the differences between modes matter, and since Mode 0 and Mode 1 share the same tone curve, their difference comes from the temporal behavior.
- **Visibility of the smoothing.** The reference is Mode 1 and the test is Mode 0, both on the same office monitor model (and the same for Mode 3 and Mode 2). This directly asks how visible the change made by the smoothing is. A score near 10 would mean the smoothing changes nothing a viewer could see.

ColorVideoVDP needs the exact pixels the tone mapper produced, because compression artifacts would count as differences. I added a lossless output mode to the program (FFV1 video in RGB, used when the output file ends in `.mkv`) and decoded the HDR reference exactly as the tone mapper decodes it. The metric runs with PyTorch, so I ran this evaluation on my MacBook Air (Apple M3) with the CPU build of the tone mapper. The CPU and CUDA builds produce the same output to within 1 of 255 levels, and the CPU build on the laptop reproduces the lab computer's per-frame statistics exactly (for example, the same mean pixel delta of 7.779 for Mode 0 on the welding clip).

**Table 5:** *ColorVideoVDP score in JOD of each mode's output against the HDR source over all 240 frames (higher is better). The best mode of each clip is in bold.*

| Clip | Mode 0 | Mode 1 | Mode 2 | Mode 3 |
| --- | --- | --- | --- | --- |
| `smith_welding` | 3.86 | 3.99 | 3.87 | **4.06** |
| `carousel_fireworks_06` | 4.68 | 4.68 | 4.75 | **4.80** |
| `fireplace_01` | 4.15 | 4.18 | 4.34 | **4.44** |
| `hdm_hdr_2023_pq_190000` | 1.20 | 1.43 | 1.24 | **1.47** |
| `beerfest_lightshow_01` | -10.73 | **-10.40** | -12.10 | -10.97 |

**Table 6:** *ColorVideoVDP score in JOD between the per-frame and the temporal version of each operator over all 240 frames, both on the office monitor model. 10 JOD means no visible change. The last column repeats the exposure jitter reduction of Table 4 for comparison.*

| Clip | Mode 0 vs Mode 1 | Mode 2 vs Mode 3 | Jitter reduction |
| --- | --- | --- | --- |
| `beerfest_lightshow_01` | 5.19 | 4.68 | 41.3% |
| `smith_welding` | 7.14 | 6.58 | 89.7% |
| `hdm_hdr_2023_pq_190000` | 8.73 | 8.62 | 49.1% |
| `fireplace_01` | 9.33 | 8.95 | 64.2% |
| `carousel_fireworks_06` | 9.87 | 9.75 | 87.0% |

![ColorVideoVDP results](blog_figs/vdp_jod.png)

**Figure 5:** *ColorVideoVDP results on the five clips. (a) JOD gain of each temporal mode over its per-frame version against the HDR source, from Table 5 (above 0 means the temporal mode is closer to the HDR source). (b) Visible change made by the smoothing, shown as 10 minus the JOD of Table 6, so a taller bar means a more visible change. The dashed line marks 1 JOD, the difference that 75% of observers would notice.*

Table 5 shows that every mode loses a lot against the HDR source. The scores are around 4 JOD on most clips, and they are even negative on the beerfest clip, whose stage strobes are far brighter than anything a 200 cd/m² monitor can show (JOD goes below 0 when the difference is very large). This is the cost of showing HDR content on an SDR display, and no tone mapping operator can remove it, so the scores of different clips cannot be compared with each other. Within each clip, however, the result is consistent. The temporal mode scores higher than its per-frame version in 9 of the 10 comparisons and ties in the last one (Mode 0 and Mode 1 on the carousel clip, 4.68 both) (Figure 5a), and Mode 3 is the closest to the HDR source on four of the five clips. The gains are small, from 0.00 to 0.33 JOD for the global operator and from 0.04 to 1.13 JOD for the local operator, because flicker is only a small part of the total difference from an HDR reference. The local operator gains more because Mode 3 also smooths the per-pixel scale choice, which removes the local flicker that Mode 2 adds on top of the exposure pumping.

Table 6 answers Prof. Chalmers' question about how visible the smoothing is, and it tells a more nuanced story than the jitter reduction. On the beerfest and welding clips, the smoothing changes the video by 2.9 to 5.3 JOD, which almost every viewer would notice. On the carousel clip, the change is only 0.1 to 0.3 JOD and practically invisible, although its exposure jitter dropped by 87%. The ranking of the clips by visible change is almost the reverse of their ranking by jitter reduction. The jitter reduction is a relative number, so it is large on the carousel clip even though the oscillation there is only a few percent of the brightness, which the eye barely sees. On the beerfest clip, the jitter reduction is the smallest because the strongest strobes trigger resets, but the strobes that remain below the threshold are so large that removing their pumping is very visible. So the smoothing matters exactly where flicker is strong (arc flashes and strobes), and it is harmless where flicker is mild.

Note that Table 6 measures how different the two versions look, not which one viewers prefer. The direction comes from Table 5, where the temporal version is never further from the HDR source than the per-frame one.

To see where the visible difference is, I saved ColorVideoVDP's per-pixel difference map for Mode 0 against Mode 1 on the welding clip during the first burst of arc flashes (frames 96 to 143, 6.27 JOD over this window).

![ColorVideoVDP difference map on the welding clip](blog_figs/vdp_heatmap_welding.png)

**Figure 6:** *Mode 0 (a) and Mode 1 (b) on frame 110 of the welding clip, the frame with the largest mean difference in frames 96 to 143, and ColorVideoVDP's per-pixel difference map (c) in JOD drop (0 means no visible difference, brighter means a more visible difference).*

![Visible difference over time on the welding clip](blog_figs/vdp_heatmap_curve_welding.png)

**Figure 7:** *Mean of the per-pixel difference map over frames 96 to 143 of the welding clip (red, left axis) and the frame-to-frame jump of the raw log-average luminance $$\lvert \ell_t - \ell_{t-1} \rvert$$ (gray, right axis). The dashed line marks frame 110.*

The map in Figure 6c confirms what the videos show. The visible difference is spread over the walls, the workbench and the equipment around the welder, while the arc itself differs little, because Mode 0 darkens the whole static background on every flash. Over time (Figure 7), the difference rises and falls with the arc flashes. Its peaks follow the jumps in the raw log-average luminance two frames later (correlation $$r = 0.60$$ at a two-frame lag, and about 0 without the lag), which I attribute to the delay of the metric's temporal filters.

#### Video Results

In each video below, the left half is the per-frame operator and the right half is the temporally stabilized one, split at the white line. All videos were produced by the CUDA implementation.

<video controls muted loop playsinline preload="metadata" width="100%" src="blog_figs/welding_global.mp4"></video>

**Video 1:** *`smith_welding`, Mode 0 (left) and Mode 1 (right). On the left, the dark walls around the welder dim on every arc flash. On the right, they stay steady.*

<video controls muted loop playsinline preload="metadata" width="100%" src="blog_figs/welding_local.mp4"></video>

**Video 2:** *`smith_welding`, Mode 2 (left) and Mode 3 (right) with the local operator.*

<video controls muted loop playsinline preload="metadata" width="100%" src="blog_figs/carousel_global.mp4"></video>

**Video 3:** *`carousel_fireworks_06`, Mode 0 (left) and Mode 1 (right). On the left, the whole fairground flickers with the ride lights. On the right, it stays calm.*

<video controls muted loop playsinline preload="metadata" width="100%" src="blog_figs/videodisco_global.mp4"></video>

**Video 4:** *VideoDisco (`hdm_hdr_2023_pq_190000`), Mode 0 (left) and Mode 1 (right). The scene cut at frame 213 resets the smoothing, so the new shot gets its own exposure at once.*

<video controls muted loop playsinline preload="metadata" width="100%" src="blog_figs/beerfest_global.mp4"></video>

**Video 5:** *`beerfest_lightshow_01`, Mode 0 (left) and Mode 1 (right). The strongest strobes pass the reset threshold, so some flicker remains on the right.*

### Conclusion

In this blog post, I presented a CUDA implementation of Reinhard et al.'s global and local tone mapping operators for 1080p HDR video, with a temporal extension for each, and evaluated it on five HDR clips for speed, exposure stability and perceptual visibility.

**Table 7:** *Summary of the four modes over the five clips.*

| Criterion | Mode 0 (global) | Mode 1 (global temporal) | Mode 2 (local) | Mode 3 (local temporal) |
| --- | --- | --- | --- | --- |
| CUDA frame rate (FPS) | 131.9 to 139.1 | 133.7 to 140.0 | 51.3 to 55.5 | 53.2 to 54.9 |
| Exposure jitter | Baseline | 41% to 90% lower than Mode 0 | Same exposure as Mode 0 | Same exposure as Mode 1 |
| JOD against the HDR source | Below or equal to Mode 1 on every clip | Equal (carousel) or higher than Mode 0 (+0.00 to +0.33) | Below Mode 3 on every clip | Higher than Mode 2 on every clip (+0.04 to +1.13), best overall on 4 of 5 clips |
| Visible change from smoothing | | 0.1 to 4.8 JOD against Mode 0 | | 0.3 to 5.3 JOD against Mode 2 |

The CUDA implementation runs the global modes at 132 to 140 FPS and the local modes at 51 to 55.5 FPS on a Quadro P2200, so both are real time for 24 FPS video, and the local operator is 64x to 70x faster than the single-threaded CPU reference. The temporal smoothing costs no measurable time in the global modes.

The log-space exposure smoothing with scene-cut resets lowers the exposure jitter by 41% to 90%, and ColorVideoVDP shows that the temporal modes are never further from the HDR source than the per-frame modes, and closer on 9 of 10 comparisons. The perceptual evaluation also changed how I read my own results. The jitter reduction alone suggested the biggest improvement on the carousel clip, but ColorVideoVDP shows that the change there is practically invisible, while the arc flashes of the welding clip and the strobes of the beerfest clip produce clearly visible pumping that the smoothing removes. So the temporal extension matters most exactly where per-frame tone mapping fails most visibly, and it does no harm elsewhere.

The evaluation has limits. ColorVideoVDP predicts how visible a difference is, not which version viewers prefer, so a user study would be the next step to confirm the direction suggested by Table 5. The results also use a single display model and viewing distance, and I did not tune the time constant $$\tau$$ or the reset threshold. Upcoming work includes a sweep of $$\tau$$ against visible flicker and lag, a scene-cut detector that tells strobes from real cuts (for example by comparing color histograms instead of only the mean brightness), and overlapping the copies of consecutive frames with CUDA streams to remove the remaining CPU and GPU synchronization.

I would like to thank Prof. Akyüz for the course and Prof. Alan Chalmers for suggesting the perceptual evaluation after my presentation.

### References

1. Reinhard, E., Stark, M., Shirley, P., & Ferwerda, J. (2002). Photographic Tone Reproduction for Digital Images. *ACM Transactions on Graphics*, 21(3), 267–276.
2. Boitard, R., Bouatouch, K., Cozot, R., Thoreau, D., & Gruson, A. (2012). Temporal Coherency for Video Tone Mapping. In *Proceedings of SPIE 8499, Applications of Digital Image Processing XXXV*.
3. Eilertsen, G., Wanat, R., Mantiuk, R. K., & Unger, J. (2013). Evaluation of Tone Mapping Operators for HDR-Video. *Computer Graphics Forum*, 32(7), 275–284.
4. Mantiuk, R. K., Hanji, P., Ashraf, M., Asano, Y., & Chapiro, A. (2024). ColorVideoVDP: A Visual Difference Predictor for Image, Video and Display Distortions. *ACM Transactions on Graphics*, 43(4). Code: <https://github.com/gfxdisp/ColorVideoVDP>
5. Froehlich, J., Grandinetti, S., Eberhardt, B., Walter, S., Schilling, A., & Brendel, H. (2014). Creating Cinematic Wide Gamut HDR-Video for the Evaluation of Tone Mapping Operators and HDR-Displays. In *Proceedings of SPIE 9023, Digital Photography X*.
6. Visual Media Lab, Stuttgart Media University (HdM). HdM-HDR-2014 and HdM-HDR-2023 HDR video datasets: <https://www.hdm-stuttgart.de/vmlab/hdm-hdr-2023/>
7. International Telecommunication Union. (2018). Recommendation ITU-R BT.2100-2, Image Parameter Values for High Dynamic Range Television.
8. NVIDIA Corporation. CUDA C++ Programming Guide: <https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
9. Fujita, S. TinyEXR, a tiny OpenEXR image loader and saver library: <https://github.com/syoyo/tinyexr>
