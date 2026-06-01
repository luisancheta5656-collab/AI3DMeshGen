using System;
using System.IO;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media.Imaging;

namespace AI3DMeshGen;

public partial class ImagePreviewWindow : Window
{
    public ImagePreviewWindow(string imagePath)
    {
        InitializeComponent();

        var bmp = new BitmapImage(new Uri(imagePath));
        PreviewImage.Source = bmp;

        FileNameLabel.Text   = Path.GetFileName(imagePath);
        FormatLabel.Text     = Path.GetExtension(imagePath).TrimStart('.').ToUpperInvariant();
        DimensionsLabel.Text = $"{bmp.PixelWidth} × {bmp.PixelHeight}";

        var info = new FileInfo(imagePath);
        FileSizeLabel.Text = info.Length < 1_048_576
            ? $"{info.Length / 1024.0:F1} KB"
            : $"{info.Length / 1_048_576.0:F1} MB";
    }

    private void TitleBar_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
        => DragMove();

    private void CloseButton_Click(object sender, RoutedEventArgs e)
        => Close();
}
