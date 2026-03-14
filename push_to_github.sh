#!/bin/bash

# LendGuard AI v2 - GitHub Push Script
# Usage: ./push_to_github.sh YOUR_GITHUB_USERNAME

if [ $# -eq 0 ]; then
    echo "❌ Error: Please provide your GitHub username"
    echo "Usage: ./push_to_github.sh YOUR_USERNAME"
    exit 1
fi

USERNAME=$1
REPO_URL="https://github.com/$USERNAME/LendGuard-AI-v2.git"

echo "🚀 Pushing LendGuard AI v2 to GitHub..."
echo "Repository: $REPO_URL"

# Check if remote already exists
if git remote get-url origin >/dev/null 2>&1; then
    echo "⚠️  Remote 'origin' already exists. Removing it..."
    git remote remove origin
fi

# Add remote
echo "📡 Adding remote origin..."
git remote add origin $REPO_URL

# Set main branch
echo "🌿 Setting main branch..."
git branch -M main

# Push
echo "⬆️  Pushing to GitHub..."
if git push -u origin main; then
    echo "✅ Success! Your repository is now live at:"
    echo "https://github.com/$USERNAME/LendGuard-AI-v2"
    echo ""
    echo "🌐 You can also view the live website by running:"
    echo "python -m http.server 8000 --directory website"
else
    echo "❌ Push failed. This might be due to:"
    echo "1. Repository doesn't exist - create it at https://github.com/new"
    echo "2. Authentication issues - set up a Personal Access Token"
    echo "3. Network issues - check your internet connection"
    echo ""
    echo "🔑 For authentication help:"
    echo "- Go to https://github.com/settings/tokens"
    echo "- Generate a 'classic' token with 'repo' scope"
    echo "- Use your GitHub username and token as password"
fi