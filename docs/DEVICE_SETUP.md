# Audio device setup

SNI opens the FIFINE K688 through the Behringer U-PHORIA UMC22 and the USB FIFINE K670 as two independent local input streams. No macOS Aggregate Device or virtual audio driver is required.

## Select inputs

1. Connect both microphones and grant SNI microphone access in macOS if prompted.
2. In SNI, choose the UMC22 as **K688 device** and the K670 USB input as **K670 device**. The suggested channel is 0 for each; the K688 uses one active UMC22 channel as mono.
3. Select a rate supported by both devices, preferably 48 kHz, then click **Start capture**.
4. Speak into each microphone separately and confirm its own graph moves. If not, try another channel for that device.

SNI aligns the independent streams using PortAudio ADC timestamps and resamples the reference stream to the primary stream's clock. The synchronization tab's lag control adjusts the acoustic arrival offset separately. A multi-channel device can also be selected for both microphones if different channels are used.

## Monitor and record

Choose physical headphones in **Headphones** before capture to hear the selected source. Monitoring is off by default. Start recording explicitly to save a local session; capture and graphs work without recording or headphones. Avoid speakers near the microphones to prevent feedback.

If a device is missing or cannot open at a common rate, check its connection, macOS microphone permission, channel selection, and supported sample rates. Software tests cannot verify physical signal levels, acoustic quality, or long-session stability.
