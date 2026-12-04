# AutoHoops

AutoHoops is our final project for EECS 149/249A at UC Berkeley. We're building an automated basketball shooter using the EastPoint Movin' Hoops tabletop basketball game.

The idea is to track a moving basketball hoop, predict where it'll be when the ball arrives, and time the shot accordingly. We're exploring two different ways of tracking the hoop: computer vision and IR break-beam sensors, and comparing how well each approach works.

## How it works

Our setup uses a USB webcam for computer vision, IR break-beam sensors for detecting hoop crossings, and a Raspberry Pi Pico to control a servo attached to the game's spring-loaded launcher.

We're experimenting with different firing strategies, including simple sensor-triggered firing, predicting the hoop's motion, and adjusting shot timing based on previous attempts.

One of the things we're particularly interested in is how camera-based tracking compares to break-beam-based timing in terms of accuracy, latency, and shooting performance. The game also has a random movement mode, which makes predicting the hoop's position more challenging.

## Simulation

We built a 3D simulation of the game so we can develop and test our vision code without always needing the physical setup. The model and textures were generated with Claude using reference images of the actual game.

We've gotten hoop detection and tracking working in simulation, and we're working on transferring that pipeline to the real camera setup.

## Hardware

Our setup includes:

- EastPoint Movin' Hoops basketball game
- Raspberry Pi Pico 2 W
- USB webcam
- High-torque servo for controlling the launcher
- IR break-beam sensors
- External 5V power supply

We're starting with a single servo for firing. If we have time, we'd also like to add another degree of freedom so the launcher can aim left and right.

## Current progress

We've built the simulation and vision pipeline, tested the electronics, and gotten servo control working from a MacBook. Right now we're working on mounting the servo to the launcher, getting consistent shots, and bringing the vision system from simulation to the real game.

Once everything is integrated, we'll compare camera-based and break-beam-based firing strategies to see how they perform under different hoop movement conditions.

## Team

Nathan Ou, Timothy Park, Surya Suresh

UC Berkeley — EECS 149/249A, Fall 2026
