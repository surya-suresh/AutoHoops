# AutoHoops

AutoHoops is our final project for EECS 149/249A at UC Berkeley. We're building an automated basketball shooter using the [EastPoint Movin' Hoops](https://www.google.com/search?q=EastPoint+Movin+Hoops) tabletop basketball game.

The idea is to use computer vision to track a moving basketball hoop, predict where it'll be when the ball reaches it, and time the shot accordingly.

## How it works

Our setup uses a USB webcam to track the hoops and ball, a Raspberry Pi Pico to control a servo attached to the game's spring-loaded launcher, and IR break-beam sensors for additional timing and scoring information.

We're experimenting with a few different approaches to shooting, from basic reactive firing to predicting the hoop's motion and adjusting shot timing based on previous attempts.

We're also interested in how well the system handles the game's random movement mode, where the hoops move less predictably.

## Simulation

We built a 3D simulation of the game so we can develop and test the vision code without always needing the physical setup. The model and textures were generated with Claude using reference images of the actual game.

We've gotten hoop detection and tracking working in simulation, and we're working on transferring that to the real camera setup.

## Hardware

The current setup includes:

- EastPoint Movin' Hoops basketball game
- Raspberry Pi Pico 2 W
- USB webcam
- High-torque servo for controlling the launcher
- IR break-beam sensors
- External 5V power supply

We're starting with a single servo to control firing. If we have time, we'd also like to add another degree of freedom so the launcher can aim left and right.

## Current progress

We've built the simulation and vision pipeline, tested the electronics, and gotten servo control working from a MacBook. Right now we're working on mounting the servo to the launcher, getting consistent shots, and bringing the vision system from simulation to the real game.

Once everything is integrated, we'll be testing different firing strategies and comparing how accurately they can hit the moving hoops.

## Team

Nathan Ou, Timothy Park, Surya Suresh

UC Berkeley — EECS 149/249A, Fall 2026
