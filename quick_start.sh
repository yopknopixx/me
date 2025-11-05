#!/bin/bash

# Quick Start Script for AirSim Drone Racing
# This script helps you get started quickly

echo "=========================================="
echo "AirSim Drone Racing - Quick Start"
echo "=========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "Virtual environment created!"
else
    echo "Virtual environment already exists."
fi

echo ""
echo "Activating virtual environment..."
source venv/bin/activate

echo ""
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "=========================================="
echo "Installation complete!"
echo "=========================================="
echo ""

# Check if AirSim settings exist
AIRSIM_DIR="$HOME/Documents/AirSim"
if [ ! -d "$AIRSIM_DIR" ]; then
    echo "Creating AirSim settings directory..."
    mkdir -p "$AIRSIM_DIR"
fi

if [ ! -f "$AIRSIM_DIR/settings.json" ]; then
    echo "Copying AirSim settings..."
    cp settings.json "$AIRSIM_DIR/"
    echo "Settings copied to $AIRSIM_DIR/settings.json"
else
    echo "AirSim settings already exist at $AIRSIM_DIR/settings.json"
    echo "If you want to use the provided settings, run:"
    echo "  cp settings.json $AIRSIM_DIR/settings.json"
fi

echo ""
echo "=========================================="
echo "Next Steps:"
echo "=========================================="
echo ""
echo "1. Launch AirSim (make sure it's running)"
echo ""
echo "2. Visualize a track:"
echo "   python visualize_track.py --track-type circular --num-gates 10"
echo ""
echo "3. Start training:"
echo "   python train_ppo.py --mode train --track-type circular --num-gates 10"
echo ""
echo "4. Monitor training with TensorBoard:"
echo "   tensorboard --logdir logs/"
echo ""
echo "5. Test trained model:"
echo "   python train_ppo.py --mode test --model-path models/ppo_drone_racing_final"
echo ""
echo "=========================================="
echo "For more information, see README.md"
echo "=========================================="
