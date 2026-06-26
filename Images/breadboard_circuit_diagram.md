# ECG Motion Artifact Project Breadboard Circuit Diagram

```mermaid
flowchart TD
    subgraph Breadboard
        BR[Breadboard]
        PR[+ Rail 3.3V]
        NR[- Rail GND]
    end

    subgraph Arduino Uno
        AN[Arduino Uno]
        ANA0[A0]
        ANA4[A4 SDA]
        ANA5[A5 SCL]
        AN5V[5V]
        ANGND[GND]
    end

    subgraph AD8232 ECG Sensor
        AD[AD8232]
        ADOUT[OUTPUT]
        ADLOP[LO+]
        ADLOM[LO-]
        ADRL[RL]
        ADVCC[VCC]
        ADGND[GND]
    end

    subgraph MPU6050
        MPU[MPU6050]
        MPUSDA[SDA]
        MPUSCL[SCL]
        MPUVCC[VCC]
        MPUGND[GND]
    end

    subgraph Electrodes
        E1[Electrode RA]
        E2[Electrode LA]
        E3[Electrode RL]
    end

    subgraph Wires
        JW[Jumper Wires]
    end

    AN --> ANA0
    AN --> ANA4
    AN --> ANA5
    AN --> AN5V
    AN --> ANGND

    ANA0 --> ADOUT
    ANA4 --> MPUSDA
    ANA5 --> MPUSCL
    AN5V --> PR
    ANGND --> NR

    AD --> ADOUT
    AD --> ADLOP
    AD --> ADLOM
    AD --> ADRL
    AD --> ADVCC
    AD --> ADGND

    ADLOP --> E1
    ADLOM --> E2
    ADRL --> E3
    ADVCC --> PR
    ADGND --> NR

    MPU --> MPUSDA
    MPU --> MPUSCL
    MPU --> MPUVCC
    MPU --> MPUGND

    MPUSDA --> ANA4
    MPUSCL --> ANA5
    MPUVCC --> PR
    MPUGND --> NR

    JW --> BR
    BR --> PR
    BR --> NR
```