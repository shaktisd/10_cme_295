import numpy as np
import math
import sys
import os

# Try to import matplotlib for visualization
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def get_positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """
    Compute the Positional Encoding matrix as described in 'Attention Is All You Need'.
    
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    
    Args:
        seq_len (int): Length of the sequence (number of positions).
        d_model (int): Dimensionality of the embedding.
        
    Returns:
        np.ndarray: Matrix of shape (seq_len, d_model) containing positional encodings.
    """
    # Create a matrix of positions: [0, 1, 2, ..., seq_len-1] reshaped to (seq_len, 1)
    position = np.arange(seq_len)[:, np.newaxis]
    
    # Create a matrix of dimensions: [0, 1, 2, ..., d_model-1]
    div_term = np.exp(np.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
    
    # Initialize the positional encoding matrix
    pe = np.zeros((seq_len, d_model))
    
    # Apply sin to even indices in the array; 2i
    pe[:, 0::2] = np.sin(position * div_term)
    
    # Apply cos to odd indices in the array; 2i+1
    pe[:, 1::2] = np.cos(position * div_term)
    
    return pe

def print_math_explanation(pos: int, idx: int, d_model: int):
    """
    Prints the detailed mathematical calculation for a specific cell in the PE matrix.
    """
    if idx % 2 == 0:
        func_name = "sin"
        i = idx // 2
    else:
        func_name = "cos"
        i = (idx - 1) // 2
        
    exponent = (2 * i) / d_model
    denominator = 10000 ** exponent
    argument = pos / denominator
    
    print(f"\n--- Math Breakdown for PE(pos={pos}, dim={idx}) ---")
    print(f"Index type: {'Even (Sin)' if idx % 2 == 0 else 'Odd (Cos)'}")
    print(f"i (pair index): {i}")
    print(f"Exponent term (2i/d_model): {exponent:.4f}")
    print(f"Denominator (10000^(2i/d_model)): {denominator:.4f}")
    print(f"Argument (pos / denominator): {argument:.4f}")
    print(f"Result ({func_name}({argument:.4f})): {np.sin(argument) if idx % 2 == 0 else np.cos(argument):.6f}")

def plot_heatmap(pe: np.ndarray):
    """
    Plots a heatmap of the positional encoding matrix.
    """
    if not HAS_MATPLOTLIB:
        print("Error: matplotlib is required for plotting. Install it via 'pip install matplotlib'.")
        return

    plt.figure(figsize=(12, 8))
    plt.pcolormesh(pe, cmap='RdBu')
    plt.xlabel('Embedding Dimension')
    plt.ylabel('Position')
    plt.title('Positional Encoding Heatmap')
    plt.colorbar()
    
    # Set axis limits to match the data exactly
    plt.xlim(0, pe.shape[1])
    plt.ylim(pe.shape[0], 0) # Invert y-axis so position 0 is at the top
    
    plt.tight_layout()
    plt.show()

def print_menu():
    print("\n" + "="*50)
    print("   POSITIONAL ENCODING EXPLORER")
    print("   ('Attention Is All You Need' Logic)")
    print("="*50)
    print("1. Generate/Regenerate Encoding Matrix")
    print("2. Inspect Specific Value (Math Breakdown)")
    print("3. View Slice of Matrix (Text Table)")
    print("4. Plot Heatmap (Visualize Patterns)")
    print("5. Change Parameters (Seq Len / D Model)")
    print("6. Exit")
    print("-" * 50)

def main():
    # Default parameters
    seq_len = 50
    d_model = 512
    pe_matrix = None

    print("Welcome! Let's explore Positional Encodings.")
    print(f"Current Settings: Sequence Length = {seq_len}, Embedding Dim = {d_model}")

    while True:
        print_menu()
        choice = input("Select an option (1-6): ").strip()

        if choice == '1':
            print(f"Generating positional encoding for seq_len={seq_len}, d_model={d_model}...")
            pe_matrix = get_positional_encoding(seq_len, d_model)
            print("Matrix generated successfully!")
            print(f"Shape: {pe_matrix.shape}")
            print(f"Sample value at PE[0, 0]: {pe_matrix[0, 0]:.6f}")
            print(f"Sample value at PE[1, 0]: {pe_matrix[1, 0]:.6f}")

        elif choice == '2':
            if pe_matrix is None:
                print("Please generate the matrix first (Option 1).")
                continue
            
            try:
                pos_input = int(input(f"Enter position to inspect (0 to {seq_len-1}): "))
                dim_input = int(input(f"Enter dimension index to inspect (0 to {d_model-1}): "))
                
                if 0 <= pos_input < seq_len and 0 <= dim_input < d_model:
                    val = pe_matrix[pos_input, dim_input]
                    print(f"\nPE[{pos_input}, {dim_input}] = {val:.6f}")
                    print_math_explanation(pos_input, dim_input, d_model)
                else:
                    print("Invalid position or dimension index.")
            except ValueError:
                print("Invalid input. Please enter integers.")

        elif choice == '3':
            if pe_matrix is None:
                print("Please generate the matrix first (Option 1).")
                continue
            
            try:
                start_pos = int(input(f"Start position (0 to {seq_len-1}): "))
                end_pos = int(input(f"End position (start to {seq_len-1}): "))
                
                if 0 <= start_pos < end_pos <= seq_len:
                    # Display a subset of dimensions for readability (e.g., first 10)
                    display_dims = min(10, d_model)
                    print(f"\nDisplaying Positions {start_pos} to {end_pos-1}, Dimensions 0 to {display_dims-1}:")
                    print("-" * 10 * display_dims)
                    
                    # Header
                    header = "Pos | " + " ".join([f"Dim {j:<4}" for j in range(display_dims)])
                    print(header)
                    print("-" * len(header))
                    
                    for p in range(start_pos, end_pos):
                        row_vals = " ".join([f"{pe_matrix[p, j]:<6.3f}" for j in range(display_dims)])
                        print(f"{p:<3} | {row_vals}")
                        
                    if d_model > display_dims:
                        print(f"... ({d_model - display_dims} more dimensions hidden)")
                else:
                    print("Invalid range.")
            except ValueError:
                print("Invalid input. Please enter integers.")

        elif choice == '4':
            if pe_matrix is None:
                print("Please generate the matrix first (Option 1).")
                continue
            
            if not HAS_MATPLOTLIB:
                print("Matplotlib not found. Cannot plot.")
            else:
                print("Generating heatmap... Close the plot window to return to the menu.")
                plot_heatmap(pe_matrix)

        elif choice == '5':
            try:
                new_seq = int(input(f"Enter new sequence length (current: {seq_len}): "))
                new_dim = int(input(f"Enter new embedding dimension (current: {d_model}): "))
                
                if new_seq > 0 and new_dim > 0:
                    seq_len = new_seq
                    d_model = new_dim
                    pe_matrix = None # Reset matrix
                    print(f"Parameters updated. Seq Len: {seq_len}, D Model: {d_model}")
                    print("Note: Please regenerate the matrix (Option 1) to apply changes.")
                else:
                    print("Values must be positive integers.")
            except ValueError:
                print("Invalid input. Please enter integers.")

        elif choice == '6':
            print("Exiting. Goodbye!")
            break
        
        else:
            print("Invalid option. Please try again.")

if __name__ == "__main__":
    main()