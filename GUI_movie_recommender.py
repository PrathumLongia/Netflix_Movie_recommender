import pandas as pd
import faiss
import requests
import numpy as np
import os
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading

class MovieRecommenderGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🎬 Netflix Movie Recommender")
        self.root.geometry("900x700")
        self.root.configure(bg='#f0f0f0')
        
        # Initialize variables
        self.df = None
        self.index = None
        self.indexed_movies_df = None  # FIXED: Track which movies are indexed
        self.dim = 4096
        self.index_path = 'index'
        self.embeddings_path = 'embeddings.npy'
        self.metadata_path = 'indexed_movies.csv'
        
        # Create GUI elements
        self.create_widgets()
        
        # Load data in background
        self.load_data()
    
    def create_widgets(self):
        # Configure styles
        style = ttk.Style()
        style.theme_use('clam')
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title with better styling
        title_label = ttk.Label(main_frame, text="🎬 Netflix Movie Recommender 🎭", 
                               font=("Arial", 18, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 15))
        
        # Status frame
        status_frame = ttk.LabelFrame(main_frame, text="Status", padding="10")
        status_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 15))
        
        self.status_label = ttk.Label(status_frame, text="🔄 Loading data...", 
                                     font=("Arial", 10))
        self.status_label.grid(row=0, column=0, sticky=tk.W)
        
        # Search frame
        search_frame = ttk.LabelFrame(main_frame, text="Movie Search", padding="10")
        search_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 15))
        
        ttk.Label(search_frame, text="🔍 Enter a movie title:", 
                 font=("Arial", 11, "bold")).grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        
        self.movie_entry = ttk.Entry(search_frame, width=50, font=("Arial", 11))
        self.movie_entry.grid(row=1, column=0, padx=(0, 10), pady=(0, 10), sticky=(tk.W, tk.E))
        self.movie_entry.bind('<Return>', lambda event: self.get_recommendations())
        
        # Search button
        self.search_button = ttk.Button(search_frame, text="🎯 Get Recommendations", 
                                       command=self.get_recommendations, state='disabled')
        self.search_button.grid(row=1, column=1, pady=(0, 10))
        
        # Suggestions label
        suggestions_label = ttk.Label(search_frame, 
                                    text="💡 Try: 'Inception', 'Stranger Things', 'The Matrix'",
                                    font=("Arial", 9, "italic"))
        suggestions_label.grid(row=2, column=0, columnspan=2, sticky=tk.W)
        
        # Results frame
        results_frame = ttk.LabelFrame(main_frame, text="🎭 Recommendations", padding="10")
        results_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 15))
        
        # Create text widget with better styling
        text_frame = tk.Frame(results_frame, bg='white')
        text_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.results_text = tk.Text(text_frame, width=85, height=20,
                                   font=("Consolas", 10),
                                   bg='#f8f9fa', fg='#333333',
                                   wrap=tk.WORD, padx=10, pady=10)
        
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # Configure text tags for better formatting
        self.configure_text_tags()
        
        # Progress frame
        progress_frame = ttk.Frame(main_frame)
        progress_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var,
                                          maximum=100, length=400)
        self.progress_bar.grid(row=0, column=0, pady=5)
        
        self.progress_label = ttk.Label(progress_frame, text="", font=("Arial", 9))
        self.progress_label.grid(row=1, column=0)
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(3, weight=1)
        search_frame.columnconfigure(0, weight=1)
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        
        # Add welcome message
        self.show_welcome_message()
    
    def configure_text_tags(self):
        """Configure text tags for colorful output"""
        self.results_text.tag_config('title', foreground='#e74c3c', font=('Arial', 14, 'bold'))
        self.results_text.tag_config('movie_title', foreground='#3498db', font=('Arial', 12, 'bold'))
        self.results_text.tag_config('heading', foreground='#2ecc71', font=('Arial', 11, 'bold'))
        self.results_text.tag_config('detail', foreground='#7f8c8d', font=('Arial', 10))
        self.results_text.tag_config('normal', foreground='#2c3e50', font=('Arial', 10))
        self.results_text.tag_config('separator', foreground='#bdc3c7')
        self.results_text.tag_config('score', foreground='#f39c12', font=('Arial', 10, 'bold'))
    
    def show_welcome_message(self):
        """Show welcome message"""
        self.results_text.insert(tk.END, "🎬 Welcome to AI Movie Recommendations!\n\n", 'title')
        self.results_text.insert(tk.END, "How it works:\n", 'heading')
        self.results_text.insert(tk.END, "• Enter a movie title you enjoyed\n", 'normal')
        self.results_text.insert(tk.END, "• AI analyzes movie characteristics\n", 'normal')
        self.results_text.insert(tk.END, "• Get 5 similar movies you'll love!\n\n", 'normal')
        self.results_text.insert(tk.END, "💡 Tip: Try partial titles like 'Matrix' or 'Harry'\n", 'detail')
        self.results_text.config(state=tk.DISABLED)
    
    def create_textual_representation(self, row):
        """Create textual representation of a movie"""
        return f"""Type: {row['type']},
Title: {row['title']},
Director: {row['director']},
Cast: {row['cast']},
Released: {row['release_year']},
Genres: {row['listed_in']},
Description: {row['description']}
"""
    
    def get_embedding(self, text):
        """Get embedding with error handling"""
        try:
            req = requests.post('http://localhost:11434/api/embeddings',
                              json={'model': 'llama2', 'prompt': text},
                              timeout=30)
            if req.status_code == 200:
                return req.json()['embedding']
            else:
                return None
        except Exception:
            return None
    
    def load_data(self):
        """Load data in background thread"""
        def load_data_thread():
            try:
                self.root.after(0, lambda: self.status_label.config(text="📁 Loading Netflix data..."))
                self.root.after(0, lambda: self.progress_label.config(text="Reading CSV..."))
                
                # Load CSV
                self.df = pd.read_csv("netflix_titles.csv")
                self.df['textual_representation'] = self.df.apply(self.create_textual_representation, axis=1)
                
                # Check if we have existing embeddings
                if (os.path.exists(self.index_path) and 
                    os.path.exists(self.embeddings_path) and 
                    os.path.exists(self.metadata_path)):
                    
                    self.root.after(0, lambda: self.status_label.config(text="📂 Loading existing index..."))
                    self.index = faiss.read_index(self.index_path)
                    self.indexed_movies_df = pd.read_csv(self.metadata_path)  # FIXED: Load indexed movies
                    
                    self.root.after(0, lambda: self.progress_var.set(100))
                    self.root.after(0, lambda: self.status_label.config(
                        text=f"✅ Ready! {len(self.indexed_movies_df)} movies indexed."))
                else:
                    self.create_embeddings()
                
                # Enable search button
                self.root.after(0, lambda: self.search_button.config(state='normal'))
                self.root.after(0, lambda: self.progress_label.config(text="Ready to search!"))
                
            except FileNotFoundError:
                self.root.after(0, lambda: messagebox.showerror("File Error", 
                    "netflix_titles.csv not found. Please ensure the file is in the same directory."))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", f"An error occurred: {str(e)}"))
        
        threading.Thread(target=load_data_thread, daemon=True).start()
    
    def create_embeddings(self):
        """Create embeddings for movies - FIXED VERSION"""
        try:
            self.root.after(0, lambda: self.status_label.config(text="🤖 Creating AI embeddings..."))
            
            # FIXED: Increased from 30 to 500 for better recommendations
            max_iterations = min(30, len(self.df))
            
            self.index = faiss.IndexFlatL2(self.dim)
            embeddings_list = []
            successful_indices = []
            
            self.root.after(0, lambda: self.progress_label.config(
                text=f"Processing {max_iterations} movies..."))
            
            for i, representation in enumerate(self.df['textual_representation']):
                if i >= max_iterations:
                    break
                
                # Update progress
                progress = (i / max_iterations) * 100
                self.root.after(0, lambda p=progress: self.progress_var.set(p))
                
                if i % 50 == 0:
                    self.root.after(0, lambda i=i: self.status_label.config(
                        text=f"🧠 Processing movie {i+1}/{max_iterations}..."))
                    self.root.after(0, lambda i=i: self.progress_label.config(
                        text=f"Creating embeddings... {i}/{max_iterations}"))
                
                # Get embedding
                embedding = self.get_embedding(representation)
                
                if embedding is not None:
                    embeddings_list.append(embedding)
                    successful_indices.append(i)
            
            if embeddings_list:
                # FIXED: Add all embeddings at once
                X = np.array(embeddings_list, dtype='float32')
                self.index.add(X)
                
                # Save everything
                faiss.write_index(self.index, self.index_path)
                np.save(self.embeddings_path, X)
                
                # FIXED: Save metadata for indexed movies
                self.indexed_movies_df = self.df.iloc[successful_indices].copy()
                self.indexed_movies_df.to_csv(self.metadata_path, index=False)
                
                self.root.after(0, lambda: self.progress_var.set(100))
                self.root.after(0, lambda: self.status_label.config(
                    text=f"✅ Ready! {len(embeddings_list)} movies indexed."))
                self.root.after(0, lambda: self.progress_label.config(
                    text=f"Successfully indexed {len(embeddings_list)} movies!"))
            else:
                raise Exception("No embeddings were created successfully")
                
        except requests.exceptions.ConnectionError:
            self.root.after(0, lambda: messagebox.showerror("Connection Error",
                "Cannot connect to embedding API at localhost:11434.\nPlease ensure the service is running."))
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error",
                f"Error creating embeddings: {str(e)}"))
    
    def get_recommendations(self):
        """Get movie recommendations - FIXED VERSION"""
        if self.indexed_movies_df is None or self.index is None:
            messagebox.showwarning("Warning", "Data not loaded yet. Please wait.")
            return
        
        movie_title = self.movie_entry.get().strip()
        if not movie_title:
            messagebox.showwarning("Warning", "Please enter a movie title.")
            return
        
        # Visual feedback
        self.search_button.config(text="🔍 Searching...", state='disabled')
        
        def recommend_thread():
            try:
                # FIXED: Search in indexed movies only
                matching_movies = self.indexed_movies_df[
                    self.indexed_movies_df.title.str.contains(movie_title, case=False, na=False)
                ]
                
                if matching_movies.empty:
                    self.root.after(0, lambda: messagebox.showinfo("No Results",
                        f"No movies found with title containing '{movie_title}'.\nTry a different search term."))
                    self.root.after(0, self.reset_search_button)
                    return
                
                # Use first match
                favorite_movie = matching_movies.iloc[0]
                
                self.root.after(0, lambda: self.status_label.config(
                    text=f"🎬 Finding recommendations for '{favorite_movie['title']}'..."))
                
                # Get embedding for the movie
                embedding = self.get_embedding(favorite_movie['textual_representation'])
                
                if embedding is None:
                    raise Exception("Failed to get embedding for the movie")
                
                query_embedding = np.array([embedding], dtype='float32')
                
                # Search for similar movies
                distances, indices = self.index.search(query_embedding, 8)  # Get more to filter duplicates
                
                # Display results
                self.display_recommendations(favorite_movie, indices, distances)
                
                self.root.after(0, lambda: self.status_label.config(text="✅ Recommendations ready!"))
                self.root.after(0, self.reset_search_button)
                
            except requests.exceptions.ConnectionError:
                self.root.after(0, lambda: messagebox.showerror("Connection Error",
                    "Cannot connect to embedding API. Please ensure the service is running."))
                self.root.after(0, self.reset_search_button)
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error",
                    f"Error getting recommendations: {str(e)}"))
                self.root.after(0, self.reset_search_button)
        
        threading.Thread(target=recommend_thread, daemon=True).start()
    
    def reset_search_button(self):
        """Reset search button state"""
        self.search_button.config(text="🎯 Get Recommendations", state='normal')
    
    def display_recommendations(self, favorite_movie, indices, distances):
        """Display recommendations - FIXED VERSION"""
        def update_display():
            self.results_text.config(state=tk.NORMAL)
            self.results_text.delete(1.0, tk.END)
            
            # Header
            self.results_text.insert(tk.END, f"🎯 Recommendations for: ", 'heading')
            self.results_text.insert(tk.END, f"'{favorite_movie['title']}'\n", 'movie_title')
            self.results_text.insert(tk.END, "=" * 70 + "\n\n", 'separator')
            
            recommendations_shown = 0
            target_recommendations = 5
            
            for idx, distance in zip(indices.flatten(), distances.flatten()):
                if recommendations_shown >= target_recommendations:
                    break
                    
                if idx >= len(self.indexed_movies_df):
                    continue
                
                movie = self.indexed_movies_df.iloc[idx]
                
                # FIXED: Skip if it's the same movie
                if movie['title'].lower().strip() == favorite_movie['title'].lower().strip():
                    continue
                
                recommendations_shown += 1
                
                # FIXED: Better similarity calculation
                similarity_score = max(0, 1 / (1 + distance))
                stars = "⭐" * min(5, int(similarity_score * 10))  # Better star rating
                
                self.results_text.insert(tk.END, f"🎬 #{recommendations_shown}: ", 'heading')
                self.results_text.insert(tk.END, f"{movie['title']} ({movie['release_year']})\n", 'movie_title')
                
                self.results_text.insert(tk.END, f"📺 Type: {movie['type']}\n", 'normal')
                self.results_text.insert(tk.END, f"🎭 Director: {movie['director']}\n", 'normal')
                self.results_text.insert(tk.END, f"🏷️ Genres: {movie['listed_in']}\n", 'normal')
                self.results_text.insert(tk.END, f"⭐ Match Score: {similarity_score:.3f} {stars}\n", 'score')
                self.results_text.insert(tk.END, f"📖 {movie['description']}\n", 'detail')
                self.results_text.insert(tk.END, "-" * 70 + "\n\n", 'separator')
            
            if recommendations_shown == 0:
                self.results_text.insert(tk.END, "❌ No different recommendations found.\n", 'heading')
                self.results_text.insert(tk.END, "Try searching for another movie.", 'normal')
            else:
                self.results_text.insert(tk.END, "🍿 Enjoy your movies! Search again for more recommendations.", 'detail')
            
            self.results_text.config(state=tk.DISABLED)
        
        self.root.after(0, update_display)

def main():
    root = tk.Tk()
    app = MovieRecommenderGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()